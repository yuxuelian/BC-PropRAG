<div align="center">

# BC-PropRAG

### 面向命题路径检索的预算约束多跳证据补全方法

**Budget-Constrained Proposition-Path Retrieval-Augmented Generation**

王兵 · 王开波 · 张兴鹏

西南石油大学 计算机与软件学院

[![Paper](https://img.shields.io/badge/Paper-Manuscript-b31b1b.svg)](#-引用)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-v0.32.0-7B68EE.svg)](https://github.com/vllm-project/vllm)
[![Embedding](https://img.shields.io/badge/Embedding-bge--m3-orange.svg)](https://huggingface.co/BAAI/bge-m3)
[![Base](https://img.shields.io/badge/Built%20on-PropRAG-2ea44f.svg)](https://github.com/ReLink-Inc/PropRAG)

**简体中文** | [English](README_en.md)

</div>

---

## 📖 简介

**BC-PropRAG** 针对命题路径检索增强生成（PropRAG）的两个瓶颈：一是**在线编码开销大**，二是**固定阅读预算下局部多跳证据缺口难以补齐**。它在 PropRAG 的离线命题图上加入两个即插即用模块，**不新增任何模型调用**：

- **模块 A：在线编码精简。** 请求级查询向量复用（A1）加内存均值路径评分（A2），在线嵌入调用从 **5 次降到 1 次**。
- **模块 B：预算约束单槽证据选择。** 在冻结的前 50 候选池上，用规范化标题词序列匹配定位**问题锚点 / 桥接锚点**；配合**高排名保护、已有锚点保护、路径唯一载体保护**三类结构保护，在**阅读段落数不变且输入 Token 非增**的约束下做单槽原位替换。

在 HotpotQA、2WikiMultiHopQA、MuSiQue 验证集（各 1000 题）上，相较复现的 PropRAG 基线 `H0`：

| 端到端 Token | 宏平均 EM | 宏平均 AC@5 | 选择阶段开销 |
|:---:|:---:|:---:|:---:|
| **−68.22% ~ −74.60%** | **+1.80 pp** | **+5.53 pp** | **≤ 0.06 s / 题** |

另外，相较同约束 MMR 与启发式基线，**全部 24 项 AC@5 对比均显著提升**（Holm 校正）；宏平均 EM 与 HippoRAG2 基本持平（+0.07 pp），端到端 Token 少 77.35%。

## ✨ 亮点

- 🔒 **严格预算保证**：逐题核验 3000 题，输入 Token 超预算 **0 题**、段落数变化 **0 题**，最大 Token 增量 Δ<sub>max</sub> = 0。
- 🧭 **结构保持**：开启路径唯一载体保护（γ=1）时，已覆盖的命题集合在替换前后保持不变（H(C₀) ⊆ H(C\*)）。
- ⚡ **零新增模型**：不依赖外部 NER、重排器或在线 LLM 过滤，只做线性词边界扫描和至多 1+|V| 次本地分词校验。
- 🧪 **可复现的评测协议**：`seed=42` 探索集冻结超参，`seed=43` 验证集只用于最终评估；使用段落级 SHA-256 唯一标识、成对 Bootstrap、精确 McNemar 检验和 Holm 多重校正。

## 🏗️ 方法总览

<p align="center">
  <img src="docs/assets/architecture.png" width="95%" alt="BC-PropRAG 架构">
</p>
<p align="center"><em>图 1　BC-PropRAG 的离线索引与在线推理解耦架构</em></p>

**离线阶段**完全沿用 PropRAG 的建图流程：OpenIE 命题抽取、命题与段落向量化、同义边连接、图构建。生成的图谱与向量库在验证期间作为**只读索引**封存。

**在线阶段**的输入是问题 *q* 和阅读预算 *K*：

1. **A1 查询复用**：问题只编码一次，得到 L2 归一化向量 **v**<sub>q</sub>，写入线程局部缓存，供两轮束搜索复用；缓存在 `finally` 中强制销毁，避免跨样本污染。
2. **A2 内存路径评分**：设 `second_stage_filter_k=0`，裁去第二阶段的路径重编码，直接用预存命题矩阵的均值向量打分：

$$
S_{\text{mem}}(q,\pi)=\left\langle \mathbf{v}_q,\ \frac{\bar{\mathbf{m}}_\pi}{\|\bar{\mathbf{m}}_\pi\|_2}\right\rangle,\qquad \bar{\mathbf{m}}_\pi=\frac{1}{L}\sum_{j=1}^{L}\mathbf{M}_P[u_j]
$$

3. 经个性化 PageRank 得到候选序列 *R*<sub>50</sub> 和选中路径 𝒫<sub>q</sub>，交给**模块 B** 选择证据，再由本地阅读器生成答案。

### 模块 B：预算约束单槽替换

<p align="center">
  <img src="docs/assets/swap_mechanism.png" width="95%" alt="单槽替换机制">
</p>
<p align="center"><em>图 2　模块 B 的预算约束单槽证据替换机制（K=5, r=3）</em></p>

| 步骤 | 说明 |
|---|---|
| **① 双级锚点发现** | **W₁**：在全尾部 *P*<sub>tail</sub>（第 6–50 位）中找标题作为完整词序列出现在问题里的段落（\|t\| ≥ 4）；**W₂**：W₁ 为空时，在窗口 *W*（第 6–25 位）中找标题出现在前两段文本里的桥接段落（\|t\| ≥ 5）。取首个命中作为 *p*⁺。 |
| **② 三类结构保护** | 高排名保护（前 *r* 位）、问题/首位标题锚点保护 𝒜、命题路径唯一载体保护 𝒰<sub>γ</sub>，由此得到可替换槽位集合 *V*。 |
| **③ Token 非增门控** | 按逆序遍历 *i* ∈ *V*，构造 *C*′ = *C*₀[*i* ← *p*⁺]；用与阅读器一致的分词器检查 τ(Prompt(q, C′)) ≤ τ(Prompt(q, C₀))。首个满足即接受，否则回退为 *C*₀。 |

<details>
<summary><b>算法伪代码（点击展开）</b></summary>

```text
输入: 问题 q, 预算 K (4≤K≤50), 窗口 w=20, 保护数 r=3, 路径保护开关 γ∈{0,1}, 只读索引 (M_P, S)
输出: 阅读上下文 C*, 答案 y
1. Scope ← {q: ∅}                                       # 线程局部缓存
2. try:  v_q ← Embed(q)  (A1);  稠密检索 + 两轮束搜索 (S_mem, k2=0, A2) + PPR → R50, P_q
3. finally: Scope ← ∅
4. if |R50|<K or K<4 or K≤r: C* ← R50[1..min(K,|R50|)]; goto 9
5. C0 ← R50[1..K]; P_tail ← R50[K+1..]; W ← R50[K+1..K+w]; 构造 W1, W2
6. p+ ← W1[1] if W1 else W2[1] if W2 else (C* ← C0; goto 9)
7. 构造保护集合 A, U_γ 与可替换下标集 V; C* ← C0
8. for i in reversed(V):  C' ← C0[i←p+];  if τ(Prompt(q,C')) ≤ τ(Prompt(q,C0)): C* ← C'; break
9. y ← Reader(Prompt(q, C*));  return (C*, y)
```

</details>

## 📊 主要结果

固定抽样验证集（各 1000 题，Top-5，统一阅读器 `Qwen3.5-9B-AWQ-4bit`）。AC@5 为段落级完整证据覆盖率；E2E Tok 为端到端 Token（嵌入 + 过滤 + 阅读）。

| 方法 | HotpotQA EM | AC@5 | E2E Tok | 2Wiki EM | AC@5 | E2E Tok | MuSiQue EM | AC@5 | E2E Tok |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| DenseRAG (BGE-M3) | 52.20 | 68.70 | 769 | 47.70 | 41.80 | 1004 | 19.60 | 17.30 | 873 |
| PropRAG + MMR (0.5) | 42.50 | 32.30 | 3174 | 43.20 | 25.20 | 3677 | 14.50 | 7.30 | 2991 |
| HippoRAG2 | 56.00 | **77.70** | 3853 | 55.70 | 69.20 | 4504 | **24.50** | 27.60 | 3995 |
| A + Budgeted-MMR (0.7) | 54.00 | 71.90 | 755 | 55.70 | 65.80 | 1005 | 22.60 | 26.50 | 863 |
| `H0`（PropRAG 复现） | 53.20 | 66.50 | 3085 | 53.60 | 63.80 | 3508 | 24.20 | 29.30 | 3030 |
| `A`（仅模块 A） | 51.50 | 65.50 | 801 | 54.30 | 62.80 | 1163 | 23.40 | 26.40 | 922 |
| `B`（仅模块 B） | **56.20** | 76.00 | 3068 | 56.90 | **72.50** | 3463 | 24.30 | **30.50** | 3013 |
| **`AB`（BC-PropRAG）** | 54.50 | 75.90 | **784** | **57.70** | 71.60 | **1115** | 24.20 | 28.70 | **900** |

<details>
<summary><b>效率分解与时延</b></summary>

**三集宏平均分项 Token**

| 方法 | 嵌入调用 | 嵌入 Token | 过滤 Token | 阅读输入 / 输出 |
|---|:-:|:-:|:-:|:-:|
| `H0` | 4.999 | 2264.80 | 0 | 933.61 / 9.24 |
| HippoRAG2 | 1.000 | 23.20 | 3059.26 | 1034.98（合计） |
| **`AB`** | **1.000** | **23.20** | 0 | **898.19** / 11.41 |

**平均请求时延（秒，10 线程，含排队）**

| 方法 | HotpotQA | 2Wiki | MuSiQue | 宏平均 |
|---|:-:|:-:|:-:|:-:|
| `H0` | 4.205 | 3.405 | 5.009 | 4.206 |
| HippoRAG2 | 5.799 | 6.586 | 5.873 | 6.086 |
| **`AB`** | 4.161 | 3.173 | 4.140 | **3.825（−9.07%）** |

模块 B 选择阶段平均只占 0.054 s，端到端时延主要由检索段和解码段决定。

</details>

<details>
<summary><b>消融与诊断</b></summary>

- **模块 A 拆分**：只开 A1 时，Token 降到 3161.5；只开 A2 时降到 1008.5。Token 节余主要来自 A2。
- **锚点消融**：去掉桥接锚点 / 问题锚点后，宏平均 AC@5 分别下降 4.17 / 2.67 pp。
- **$2\times2$ 析因交互**：EM、AC@5、Token 的交互效应置信区间都接近 0，说明 A 与 B 的增益**基本可加**。
- **单缺口修复**：初始只缺 1 个黄金段落（m<sub>q</sub>=1）的 927 题中，有 223 题被补齐（SR₁ = 24.06%）；m<sub>q</sub> ≥ 2 的题受单槽容量限制，无法一次补齐。
- **保护权衡**：关闭路径唯一载体保护（γ=0）后，EM / AC@5 分别再提升 0.40 / 0.90 pp，但完整路径载体覆盖率（PCC）从 90.19% 降到 89.13%，对应“问答质量优先”与“结构保持”两种取向。

</details>

## 🚀 快速开始

### 1. 环境

```bash
git clone https://github.com/yuxuelian/BC-PropRAG.git && cd BC-PropRAG
conda create -n bc-proprag python=3.12 -y && conda activate bc-proprag
pip install -r requirements.txt
```

### 2. 启动本地模型服务（vLLM）

论文使用 Docker 镜像 `vllm/vllm-openai:v0.32.0` 部署嵌入模型和阅读器：

```bash
# 阅读器 / OpenIE：Qwen3.5-9B AWQ 4-bit
docker run --gpus all -p 8000:8000 vllm/vllm-openai:v0.32.0 \
  --model cyankiwi/Qwen3.5-9B-AWQ-4bit

# 嵌入模型：bge-m3（1024 维，L2 归一化）
docker run --gpus all -p 8001:8000 vllm/vllm-openai:v0.32.0 \
  --model BAAI/bge-m3 --task embed
```

> 端口和启动参数请按本机 GPU 调整。论文环境为 RTX 3080 20 GB 加 RTX 4060 Ti 16 GB。

### 3. 数据

`reproduce/dataset/` 下已提供来自 [HippoRAG 2](https://huggingface.co/datasets/osunlp/HippoRAG_2) 的问题与语料（`<dataset>.json` / `<dataset>_corpus.json`）。论文的受控语料池协议（seed=43，每集 1000 题）由 `experiment/experiment_script/` 中的脚本构建。

### 4. 运行

**PropRAG 基线流程（原始入口）：**

```bash
python main.py --dataset musique --use_propositions --use_beam_search \
  --beam_width 4 --max_path_length 3 --second_stage_filter_k 40
```

**BC-PropRAG 论文实验（seed=43 验证集）：**

```bash
# 1) 构建冻结只读索引
python experiment/experiment_script/build_seed43_proprag_index.py
# 2) 运行 2×2 析因实验（H0 / A / B / AB）与对照基线
python experiment/experiment_script/run_seed43_experiment.py
# 3) 离线评分与统计检验（Bootstrap / McNemar / Holm）
python experiment/experiment_script/score_seed43_experiment.py
python experiment/experiment_script/seed43_stats_12way.py
```

> 具体参数以各脚本的 `--help` 为准。A2 对应 `--second_stage_filter_k 0`。

## 📁 项目结构

```text
BC-PropRAG/
├── main.py                         # PropRAG 原始入口（索引 + RAG-QA）
├── src/proprag/
│   ├── PropRAG.py                  # 主类：索引、检索、QA
│   ├── graph_beam_search.py        # 命题路径束搜索（模块 A2 作用点）
│   ├── embedding_store.py          # 向量存储
│   ├── information_extraction/     # OpenIE / 命题抽取
│   ├── embedding_model/ llm/       # 模型封装
│   ├── prompts/                    # 提示词模板
│   └── evaluation/                 # EM/F1 与检索评测
├── experiment/
│   ├── experiment_script/          # 论文全部实验、回放、评分与统计脚本
│   └── experiment_results/         # 实验输出
├── reproduce/dataset/              # 数据集与语料
├── outputs/                        # 预抽取 OpenIE 结果
└── docs/
    ├── assets/                     # README 插图
    └── *.md                        # 研究记录与审计文档
```

## ⚙️ 关键超参数

以下参数均在 `seed=42` 探索集上确定后冻结：

| 参数 | 含义 | 默认值 |
|---|---|:-:|
| `K` | 阅读段落数预算 | 5 |
| `r` | 高排名保护数 | 3 |
| `w` | 桥接锚点窗口长度 | 20 |
| \|t\| 下界 | 问题锚点 / 桥接锚点标题长度 | 4 / 5 |
| 桥接源段落数 | 用于 W₂ 匹配的前缀段落 | 2 |
| \|𝒫<sub>q</sub>\| | 选中路径上限 | 5 |
| γ | 路径唯一载体保护开关 | 1 |
| `second_stage_filter_k` | 第二阶段路径重编码（A2 设为 0） | 0 |
| 束宽 / 最大路径长 / PPR 阻尼 | 沿用 PropRAG | 4 / 3 / 0.5 |

## 📝 引用

如果这项工作对你有帮助，请引用：

```bibtex
@article{wang2026bcproprag,
  title   = {面向命题路径检索的预算约束多跳证据补全方法},
  author  = {王兵 and 王开波 and 张兴鹏},
  journal = {Manuscript},
  year    = {2026}
}
```

## 🙏 致谢

本仓库基于 [PropRAG](https://github.com/ReLink-Inc/PropRAG) 与 [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) 开发，感谢原作者开源代码。同时感谢 [vLLM](https://github.com/vllm-project/vllm)、[BGE-M3](https://huggingface.co/BAAI/bge-m3) 与 HotpotQA / 2WikiMultiHopQA / MuSiQue 数据集的作者。

## 📬 联系

通讯作者：王开波（kaibo0710@163.com），西南石油大学计算机与软件学院。
