<div align="center">

# BC-PropRAG

### Budget-Constrained Multi-Hop Evidence Completion for Proposition-Path Retrieval

**Budget-Constrained Proposition-Path Retrieval-Augmented Generation**

Bing Wang · Kaibo Wang · Xingpeng Zhang

School of Computer Science and Software Engineering, Southwest Petroleum University

[![Paper](https://img.shields.io/badge/Paper-Manuscript-b31b1b.svg)](#-citation)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-v0.32.0-7B68EE.svg)](https://github.com/vllm-project/vllm)
[![Embedding](https://img.shields.io/badge/Embedding-bge--m3-orange.svg)](https://huggingface.co/BAAI/bge-m3)
[![Base](https://img.shields.io/badge/Built%20on-PropRAG-2ea44f.svg)](https://github.com/ReLink-Inc/PropRAG)

[简体中文](README.md) | **English**

</div>

---

## 📖 Overview

**BC-PropRAG** targets two bottlenecks of proposition-path RAG (PropRAG): **high online encoding cost**, and **local multi-hop evidence gaps that are hard to fill under a fixed reading budget**. On top of PropRAG's offline proposition graph, it adds two plug-in modules with **zero additional model calls**:

- **Module A: lean online encoding.** Request-level query-vector reuse (A1) plus in-memory mean path scoring (A2) cut online embedding calls from **5 to 1**.
- **Module B: budget-constrained single-slot evidence selection.** On a frozen top-50 candidate pool, normalized title word-sequence matching locates **question anchors / bridge anchors**. Three structural protections (**top-rank**, **existing-anchor**, **path unique-carrier**) guard the context, and a single in-place swap is performed with **the same number of passages and non-increasing input tokens**.

On HotpotQA, 2WikiMultiHopQA and MuSiQue (1,000 validation questions each), compared with the reproduced PropRAG baseline `H0`:

| End-to-end tokens | Macro EM | Macro AC@5 | Selection overhead |
|:---:|:---:|:---:|:---:|
| **−68.22% ~ −74.60%** | **+1.80 pp** | **+5.53 pp** | **≤ 0.06 s / query** |

All **24 AC@5 comparisons** against same-constraint MMR and heuristic baselines are significant (Holm-corrected). Macro EM is on par with HippoRAG2 (+0.07 pp) while using 77.35% fewer end-to-end tokens.

## ✨ Highlights

- 🔒 **Strict budget guarantee**: per-query audit of 3,000 questions shows **0** over-budget inputs, **0** changes in passage count, and Δ<sub>max</sub> = 0.
- 🧭 **Structure preservation**: with unique-carrier protection on (γ=1), covered propositions are preserved (H(C₀) ⊆ H(C\*)).
- ⚡ **No new models**: no external NER, reranker or online LLM filter; only a linear word-boundary scan and at most 1+|V| local tokenizer checks.
- 🧪 **Reproducible protocol**: hyperparameters frozen on the `seed=42` exploration set; the `seed=43` validation set is used only for final evaluation. Passage-level SHA-256 IDs, paired bootstrap, exact McNemar tests and Holm correction.

## 🏗️ Architecture

<p align="center">
  <img src="docs/assets/architecture_en.png" width="95%" alt="BC-PropRAG architecture">
</p>
<p align="center"><em>Figure 1. Decoupled offline-index / online-inference architecture of BC-PropRAG.</em></p>

**Offline**, the PropRAG pipeline is reused unchanged: OpenIE proposition extraction, proposition and passage embedding, synonym edges, and graph construction. The graph and vector store are sealed as a **read-only index** during validation.

**Online**, given question *q* and reading budget *K*:

1. **A1 query reuse**: *q* is encoded once into an L2-normalized **v**<sub>q</sub>, cached thread-locally and reused by both beam-search rounds; the cache is destroyed in `finally` to prevent cross-sample leakage.
2. **A2 in-memory path scoring**: `second_stage_filter_k=0` removes second-stage path re-encoding; paths are scored with the mean of pre-stored proposition vectors:

$$
S_{\text{mem}}(q,\pi)=\left\langle \mathbf{v}_q,\ \frac{\bar{\mathbf{m}}_\pi}{\|\bar{\mathbf{m}}_\pi\|_2}\right\rangle,\qquad \bar{\mathbf{m}}_\pi=\frac{1}{L}\sum_{j=1}^{L}\mathbf{M}_P[u_j]
$$

3. Personalized PageRank yields the candidate list *R*<sub>50</sub> and selected paths 𝒫<sub>q</sub>; **Module B** selects evidence and a local reader generates the answer.

### Module B: Budget-Constrained Single-Slot Swap

<p align="center">
  <img src="docs/assets/swap_mechanism_en.png" width="95%" alt="Single-slot swap mechanism">
</p>
<p align="center"><em>Figure 2. Budget-constrained single-slot evidence swap in Module B (K=5, r=3).</em></p>

| Step | Description |
|---|---|
| **① Two-level anchor discovery** | **W₁**: passages in the full tail *P*<sub>tail</sub> (ranks 6–50) whose title appears as a whole word sequence in the question (\|t\| ≥ 4). **W₂**: if W₁ is empty, bridge passages in window *W* (ranks 6–25) whose title appears in the text of the top-2 passages (\|t\| ≥ 5). The first hit becomes *p*⁺. |
| **② Structural protection** | Top-rank protection (first *r*), question/top-1 title-anchor protection 𝒜, and path unique-carrier protection 𝒰<sub>γ</sub> define the replaceable slots *V*. |
| **③ Token non-increase gate** | Iterate *i* ∈ *V* in reverse, build *C*′ = *C*₀[*i* ← *p*⁺], and accept the first one with τ(Prompt(q, C′)) ≤ τ(Prompt(q, C₀)) using the reader's tokenizer; otherwise fall back to *C*₀. |

<details>
<summary><b>Algorithm (click to expand)</b></summary>

```text
Input : question q, budget K (4≤K≤50), window w=20, protect r=3, path-protect γ∈{0,1}, read-only index (M_P, S)
Output: context C*, answer y
1. Scope ← {q: ∅}                                        # thread-local cache
2. try:  v_q ← Embed(q) (A1);  dense retrieval + 2-round beam search (S_mem, k2=0, A2) + PPR → R50, P_q
3. finally: Scope ← ∅
4. if |R50|<K or K<4 or K≤r: C* ← R50[1..min(K,|R50|)]; goto 9
5. C0 ← R50[1..K]; P_tail ← R50[K+1..]; W ← R50[K+1..K+w]; build W1, W2
6. p+ ← W1[1] if W1 else W2[1] if W2 else (C* ← C0; goto 9)
7. build protection sets A, U_γ and replaceable slots V; C* ← C0
8. for i in reversed(V):  C' ← C0[i←p+];  if τ(Prompt(q,C')) ≤ τ(Prompt(q,C0)): C* ← C'; break
9. y ← Reader(Prompt(q, C*));  return (C*, y)
```

</details>

## 📊 Main Results

Fixed validation sets (1,000 questions each, Top-5, unified reader `Qwen3.5-9B-AWQ-4bit`). AC@5 = passage-level all-evidence coverage; E2E Tok = embedding + filtering + reading tokens.

| Method | HotpotQA EM | AC@5 | E2E Tok | 2Wiki EM | AC@5 | E2E Tok | MuSiQue EM | AC@5 | E2E Tok |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| DenseRAG (BGE-M3) | 52.20 | 68.70 | 769 | 47.70 | 41.80 | 1004 | 19.60 | 17.30 | 873 |
| PropRAG + MMR (0.5) | 42.50 | 32.30 | 3174 | 43.20 | 25.20 | 3677 | 14.50 | 7.30 | 2991 |
| HippoRAG2 | 56.00 | **77.70** | 3853 | 55.70 | 69.20 | 4504 | **24.50** | 27.60 | 3995 |
| A + Budgeted-MMR (0.7) | 54.00 | 71.90 | 755 | 55.70 | 65.80 | 1005 | 22.60 | 26.50 | 863 |
| `H0` (PropRAG repro.) | 53.20 | 66.50 | 3085 | 53.60 | 63.80 | 3508 | 24.20 | 29.30 | 3030 |
| `A` (Module A only) | 51.50 | 65.50 | 801 | 54.30 | 62.80 | 1163 | 23.40 | 26.40 | 922 |
| `B` (Module B only) | **56.20** | 76.00 | 3068 | 56.90 | **72.50** | 3463 | 24.30 | **30.50** | 3013 |
| **`AB` (BC-PropRAG)** | 54.50 | 75.90 | **784** | **57.70** | 71.60 | **1115** | 24.20 | 28.70 | **900** |

<details>
<summary><b>Efficiency and latency</b></summary>

**Macro-averaged token breakdown**

| Method | Embed calls | Embed tokens | Filter tokens | Reader in / out |
|---|:-:|:-:|:-:|:-:|
| `H0` | 4.999 | 2264.80 | 0 | 933.61 / 9.24 |
| HippoRAG2 | 1.000 | 23.20 | 3059.26 | 1034.98 (total) |
| **`AB`** | **1.000** | **23.20** | 0 | **898.19** / 11.41 |

**Mean request latency (s, 10 threads, incl. queueing)**

| Method | HotpotQA | 2Wiki | MuSiQue | Macro |
|---|:-:|:-:|:-:|:-:|
| `H0` | 4.205 | 3.405 | 5.009 | 4.206 |
| HippoRAG2 | 5.799 | 6.586 | 5.873 | 6.086 |
| **`AB`** | 4.161 | 3.173 | 4.140 | **3.825 (−9.07%)** |

Module B selection takes only 0.054 s on average; latency is dominated by retrieval and decoding.

</details>

<details>
<summary><b>Ablations and diagnostics</b></summary>

- **Module A split**: A1 alone reduces tokens to 3161.5; A2 alone to 1008.5. Most savings come from A2.
- **Anchor ablation**: removing bridge / question anchors lowers macro AC@5 by 4.17 / 2.67 pp.
- **2×2 factorial interaction**: CIs of the interaction on EM, AC@5 and tokens are all close to 0, so the gains of A and B are **approximately additive**.
- **Single-gap repair**: among 927 questions missing exactly one gold passage (m<sub>q</sub>=1), 223 are completed (SR₁ = 24.06%); questions with m<sub>q</sub> ≥ 2 exceed single-slot capacity.
- **Protection trade-off**: disabling unique-carrier protection (γ=0) adds +0.40 / +0.90 pp EM / AC@5 but lowers path-carrier coverage (PCC) from 90.19% to 89.13%, i.e. QA-quality-first vs. structure-preserving modes.

</details>

## 🚀 Quick Start

### 1. Environment

```bash
git clone https://github.com/yuxuelian/BC-PropRAG.git && cd BC-PropRAG
conda create -n bc-proprag python=3.12 -y && conda activate bc-proprag
pip install -r requirements.txt
```

### 2. Local model services (vLLM)

The paper serves the embedder and reader with Docker image `vllm/vllm-openai:v0.32.0`:

```bash
# Reader / OpenIE: Qwen3.5-9B AWQ 4-bit
docker run --gpus all -p 8000:8000 vllm/vllm-openai:v0.32.0 \
  --model cyankiwi/Qwen3.5-9B-AWQ-4bit

# Embedder: bge-m3 (1024-d, L2-normalized)
docker run --gpus all -p 8001:8000 vllm/vllm-openai:v0.32.0 \
  --model BAAI/bge-m3 --task embed
```

> Adjust ports and flags to your GPUs. Paper setup: RTX 3080 20 GB + RTX 4060 Ti 16 GB.

### 3. Data

Questions and corpora from [HippoRAG 2](https://huggingface.co/datasets/osunlp/HippoRAG_2) are provided in `reproduce/dataset/` (`<dataset>.json` / `<dataset>_corpus.json`). The controlled-corpus protocol (seed=43, 1,000 questions per dataset) is built by scripts in `experiment/experiment_script/`.

### 4. Run

**PropRAG baseline (original entry):**

```bash
python main.py --dataset musique --use_propositions --use_beam_search \
  --beam_width 4 --max_path_length 3 --second_stage_filter_k 40
```

**BC-PropRAG paper experiments (seed=43):**

```bash
# 1) build the frozen read-only index
python experiment/experiment_script/build_seed43_proprag_index.py
# 2) run the 2×2 factorial (H0 / A / B / AB) and baselines
python experiment/experiment_script/run_seed43_experiment.py
# 3) offline scoring and statistics (Bootstrap / McNemar / Holm)
python experiment/experiment_script/score_seed43_experiment.py
python experiment/experiment_script/seed43_stats_12way.py
```

> See each script's `--help` for exact options. A2 corresponds to `--second_stage_filter_k 0`.

## 📁 Project Structure

```text
BC-PropRAG/
├── main.py                         # original PropRAG entry (index + RAG-QA)
├── src/proprag/
│   ├── PropRAG.py                  # main class: indexing, retrieval, QA
│   ├── graph_beam_search.py        # proposition-path beam search (A2)
│   ├── embedding_store.py          # vector store
│   ├── information_extraction/     # OpenIE / proposition extraction
│   ├── embedding_model/ llm/       # model wrappers
│   ├── prompts/                    # prompt templates
│   └── evaluation/                 # EM/F1 and retrieval metrics
├── experiment/
│   ├── experiment_script/          # all paper experiments, replay, scoring, stats
│   └── experiment_results/         # outputs
├── reproduce/dataset/              # datasets and corpora
├── outputs/                        # pre-extracted OpenIE results
└── docs/
    ├── assets/                     # README figures
    └── *.md                        # research notes and audits
```

## ⚙️ Key Hyperparameters

All frozen on the `seed=42` exploration set:

| Parameter | Meaning | Default |
|---|---|:-:|
| `K` | reading budget (passages) | 5 |
| `r` | top-rank protection | 3 |
| `w` | bridge-anchor window | 20 |
| \|t\| lower bound | question / bridge anchor title length | 4 / 5 |
| bridge sources | prefix passages used for W₂ | 2 |
| \|𝒫<sub>q</sub>\| | max selected paths | 5 |
| γ | path unique-carrier protection | 1 |
| `second_stage_filter_k` | second-stage path re-encoding (0 for A2) | 0 |
| beam / max path len / PPR damping | inherited from PropRAG | 4 / 3 / 0.5 |

## 📝 Citation

```bibtex
@article{wang2026bcproprag,
  title   = {Budget-Constrained Multi-Hop Evidence Completion for Proposition-Path Retrieval},
  author  = {Wang, Bing and Wang, Kaibo and Zhang, Xingpeng},
  journal = {Manuscript},
  year    = {2026}
}
```

## 🙏 Acknowledgements

Built upon [PropRAG](https://github.com/ReLink-Inc/PropRAG) and [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG); we thank the authors for open-sourcing their code. We also thank [vLLM](https://github.com/vllm-project/vllm), [BGE-M3](https://huggingface.co/BAAI/bge-m3), and the authors of HotpotQA, 2WikiMultiHopQA and MuSiQue.

## 📬 Contact

Corresponding author: Kaibo Wang (kaibo0710@163.com), School of Computer Science and Software Engineering, Southwest Petroleum University.
