# PropRAG 与 HippoRAG 实际结果：精筛机制与公平性审计

## 1. 结论

**当前这两批结果可以对齐比较，但不能当作严格同预算的算法比较。** 问题、Gold、corpus 一致；然而上下文预算、生成上限、reader 提示/输出行为、抽取来源和 F1 口径存在差异。

最重要的发现：

1. **HippoRAG 是 Top-5；PropRAG 这批实验的记录指向 Top-10 上下文，不是原生默认的 Top-5。** 所有 3,000 题均保存 10 段，且 `resource.context_characters` 精确等于 10 段正文字符总数。缺少该实验 runner 和完整请求记录，因此这是完整产物核验的强证据，不冒充请求体的直接证明。
2. **将检索截断统一到 Top-5 后，PropRAG 在三个数据集的 Recall@5 都低于 HippoRAG。** Full-evidence@5 同样没有优势：MuSiQue 基本持平，另外两个明显较低。
3. PropRAG 在 HotpotQA、MuSiQue 上 EM 分别高 1.5、1.6 个百分点，但这是 Top-10 对 Top-5、不同 reader 协议的结果，不能归功于精筛算法。
4. 2Wiki 中，PropRAG 即使记录了更多上下文，EM 仍低 4.5 个百分点。
5. **“精筛”不是 cross-encoder 或 LLM 逻辑验证，而是命题路径 embedding 重评分 + 局部图 PPR。** 相似度高不代表推理链有效。

因此，用户“没有发现它有什么优势”的观察有实际数据支持：**至少当前索引和运行配置下，没有证据表明 PropRAG 的检索排序优于 HippoRAG。** 不能由此推广为所有模型、原生命题抽取和所有数据集上都无效。

## 2. 本次比较哪些结果

PropRAG 主结果：

```text
/home/kaibo/PropRAG/experiment/experiment_results/
  proprag-main-2026-10-10/concurrent-C1-f9b6ff6/full-all-C1/
    {hotpotqa,musique,two_wiki}/
```

HippoRAG 主结果：

```text
/home/kaibo/DCF-RAG/baseline/HippoRAG/experiment/experiment_results/
  hipporag_baseline/native_hipporag2_top5/
    {hotpotqa,musique,two_wiki}/
```

选择理由：每边、每个数据集均 1,000 题；不把 smoke-1/10/100 与完整主结果混用，也不把 smoke 前缀作为独立额外样本。

核验材料：PropRAG `items/*.json`、`per-query-offline-metrics.jsonl`、`run-manifest.json`；HippoRAG `runtime-traces.jsonl`、`offline-metrics.json`、`run-manifest.json`；两边 shared corpus/runtime/Gold；当前检索源码与 HippoRAG runner。

本次只读取、离线计算既有结果，没有调用模型、重新检索或重新生成。

## 3. 他们能公平比较吗？

| 条件 | 核验结果 | 判断 |
|---|---|---|
| 问题集合 | 每数据集两边 1,000 个唯一 ID，一一对应 | 一致 |
| 问题文本 | 两边与 Gold 的 question 全部一致 | 一致 |
| ordered ID hash | 三个数据集均一致 | 一致 |
| Gold | 本地 PropRAG Gold SHA256 与 HippoRAG manifest 一致 | 一致 |
| corpus/runtime | 两边 corpus.jsonl、runtime.jsonl、corpus-manifest.json 按字节 hash 相同 | 一致 |
| embedding | BGE-M3，同一 loopback endpoint | 模型标签一致；历史服务权重未独立核验 |
| reader | Qwen3.5-9B-AWQ-4bit，同一 endpoint，temperature=0，thinking=false | 标签与主要设置一致，不等于完整请求协议一致 |
| 最终上下文 | H 明确 Top-5；P 保存 10 段且字符统计对应 Top-10 | **不一致** |
| 生成 token 上限 | P=4000；H=2000 | **不一致** |
| reader 模板 | H few-shot Thought/Answer；P 缺少实验 runner，请求模板不可直接复核 | **未统一**；实际输出风格明显不同 |
| 知识抽取来源 | P 复用 Gemma 既有 triples 文本化命题；H manifest 为 Qwen OpenIE | **不一致**，不能隔离路径搜索贡献 |
| 检索指标 | P 已发布 @10；H 已发布 @5 | **不一致**，本次统一重算 @5 |
| Token-F1 | P 结果匹配标点换空格；H evaluator 删除标点 | **不一致**，本次统一删除标点重算 |
| 时延与请求数 | 输出长度不同；H 请求 ledger 漏记过滤调用 | **不能直接当检索效率比较** |

### 可以做的比较

- 同问题、同 Gold、同 corpus 下的**当前完整系统结果**，必须标明不同预算。
- 使用既有最终排名，统一到 Top-1/2/5 的检索证据覆盖比较，不需要模型调用。
- 使用既有答案，统一 EM/F1 评分口径，仍保留上下文和提示差异的限定。

### 不能直接做的比较

- 不能用 P 的 Recall@10 对 H 的 Recall@5 证明排序更强。
- 不能用当前答案证明同样 Top-5 下 PropRAG 更强。
- 不能把端到端时延差全部解释为 beam search 比 LLM filter 快。
- 不能将不同抽取产物带来的变化全部归因于路径搜索。

## 4. PropRAG 到底怎样“精筛”

这里实际有两个尺度的筛选，需要区分。

### 4.1 段落范围粗筛：先全图，再缩小候选范围

当前 `PropRAG.py:prepare_retrieval_objects` 初始化：

```text
beam_width=200
max_path_length=1
embedding_combination=average
```

所以全图第一阶段主要是**单命题相似度选择**，不是在全图里执行三跳推理。

随后 `graph_search_with_proposition_entities`：

1. 计算 query—passage 稠密分数。
2. 选择初步命题路径的实体：路径取前 20，实体最多取前 40，并赋初始权重。
3. 将实体信号和 passage 稠密信号合并，运行全图 PPR（damping=0.75）。
4. 取前 50 个 passages 及其邻接实体，构建诱导子图。
5. 只在这些 passages 的命题集合中执行更深的路径搜索。

**Top-50 是检索内部的聚焦候选集，不是给 reader 的 50 段上下文。**

### 4.2 路径精筛：average 评分 → Top-40 concatenate 重编码

实验构建报告配置为：

```text
beam_width=4
max_path_length=3
second_stage_filter_k=40
```

`graph_beam_search.py:find_paths` 的聚焦搜索逻辑：

1. 对候选命题计算 query 相似度，最多选 200 个初始命题，再按 beam width 保留初始 beam。
2. 根据共享实体或相似实体扩展路径，最多扩展到 3 个命题。
3. 候选路径先用已有命题 embedding 的平均表示评分：

```text
s_average(q, path) = cos(embedding(q), mean(embedding(p_i)))
```

4. 若候选数超过 beam width，则取前 40 个候选，将每条路径上的命题文本拼接成一段，重新调用 embedding model：

```text
s_concat(q, path) = cos(embedding(q), embedding(p_1 + " " + ... + p_m))
```

5. 按新相似度排序，保留 beam width=4 个候选用于下一深度。
6. 最后会把不同深度保留下来的路径混合排序，而不是只输出三跳路径。

**它不是：**
- 用 cross-encoder 对 query/path 做交互式打分；
- 用 LLM 检查每个推理步骤是否成立；
- 检查所有问题约束是否被覆盖；
- 验证最终答案必然能由这条路径推出。

而且代码为了“并行推理”，允许把部分初始高分命题作为无实体连接的扩展；因此也不能将每条 path 都描述成严格连通的逻辑推导链。

### 4.3 精筛后的路径还不是最终 reader 上下文

路径搜索后：

1. 取前 5 条 focused paths，提取相关实体。
2. 路径实体和初始路径实体信号进行合并，并结合 passage 稠密分数。
3. 在子图上再做 PPR（damping=0.45）。
4. 用子图结果更新 passage 分数，非聚焦 passage 分数缩放，再排序。
5. **最终选择的是完整 passages，不是直接把 5 条路径/若干命题当上下文。**

路径对最终答案的影响要经过“路径 → 实体权重 → PPR → 段落排序 → reader”多次转换；路径本身看起来合理，并不保证最终 Top-K 段落覆盖关键证据。

依据：`src/proprag/PropRAG.py:graph_search_with_proposition_entities`；`src/proprag/graph_beam_search.py:find_paths`、`batch_score_paths`。

## 5. PropRAG 实际上下文怎么取？

### 5.1 原生默认和当前实验不同

原生 `PropRAG.py:qa` 确实是：

```python
retrieved_passages = query_solution.docs[:self.global_config.qa_top_k]
```

`BaseConfig.qa_top_k` 默认 5。但这不能说明当前实验 runner 也是 5。

实际 3,000 个 item 的核验结果：

| 数据集 | P 每题保存段落数 | P context_characters 对应全部 10 段的题数 | H 每题段落数 |
|---|---:|---:|---:|
| HotpotQA | 10 | 1000/1000 | 5 |
| MuSiQue | 10 | 1000/1000 | 5 |
| 2Wiki | 10 | 1000/1000 | 5 |

P 的 `retrieved_passage_keys` 实际形式为 `chunk-` 加完整 title/newline/text。去掉前缀后，可以还原完整段落，而不是只能看到不透明 ID。

**审计判断：当前实验记录应按“Top-10 上下文”处理，而不能用原生默认值辩称它也是 Top-5。** 不过，若需要严格证明完整请求究竟包含哪些段落、是否截断或附加路径，还需找回实验 runner/请求日志；当前 item 本身不包含完整 messages。

### 5.2 上下文字符量

以下均为正文字符总数，不含提示模板，不能等同 tokenizer token 数。

| 数据集 | P Top-10 平均字符 | P 既有排名前5平均字符 | H Top-5 平均字符 |
|---|---:|---:|---:|
| HotpotQA | 5,968.6 | 2,824.2 | 2,824.0 |
| MuSiQue | 6,534.8 | 3,156.6 | 3,322.2 |
| 2Wiki | 6,920.9 | 3,254.0 | 5,107.6 |

Top-K 相同也不必然代表 token 预算相同，例如 2Wiki 的 H 前 5 段明显更长。严格比较可以同时报告固定 K 和固定 token-budget 两种条件。

## 6. 统一 Top-5 后，检索到底谁好？

本次使用同一份 Gold evidence，按完整 `title + '\n' + text` 精确匹配，离线从 P 的既有前 10 排名截取前 5。

- Recall@K：每题命中的 Gold 段落数 / Gold 段落数，再取问题平均。
- Full evidence@K：该题所有 Gold 段落是否都被命中，再取问题平均。
- 不依赖答案生成结果，不需要重新调用模型。

### 6.1 同 K 检索结果

| 数据集 | 系统 | Recall@1 | Recall@2 | Recall@5 | Full evidence@5 |
|---|---|---:|---:|---:|---:|
| HotpotQA | PropRAG | 39.20% | 64.10% | 81.50% | 67.10% |
| HotpotQA | HippoRAG | **42.40%** | **71.30%** | **89.90%** | **80.60%** |
| MuSiQue | PropRAG | 26.775% | 41.70% | 56.20% | 30.20% |
| MuSiQue | HippoRAG | **28.925%** | **44.875%** | **59.783%** | **30.50%** |
| 2Wiki | PropRAG | 39.95% | 65.925% | 81.575% | 59.90% |
| 2Wiki | HippoRAG | **40.95%** | **72.025%** | **89.275%** | **73.90%** |

P 相对 H 的 Recall@5 差值为：**−8.40、−3.583、−7.70 个百分点**。

Full evidence@5 差值为：**−13.50、−0.30、−14.00 个百分点**。

这比直接比较“P Recall@10 对 H Recall@5”更能说明当前结果的排序质量。

### 6.2 逐题比较也不支持“只是少数极端样本拉低”

| 数据集 | P 的 Recall@5 更好 | H 的 Recall@5 更好 | 相同 |
|---|---:|---:|---:|
| HotpotQA | 62 | 210 | 728 |
| MuSiQue | 177 | 246 | 577 |
| 2Wiki | 74 | 251 | 675 |

但这仍是**当前不同抽取索引**的系统级比较，不能单独判断损失来自命题文本化、路径搜索还是 PPR 组合。

### 6.3 增加到 Top-10 给 P 带来了多少覆盖提升

| 数据集 | P Recall@5 → @10 | P Full@5 → @10 | H Recall@5 / Full@5 |
|---|---|---|---|
| HotpotQA | 81.50% → 90.55% | 67.10% → 82.30% | 89.90% / 80.60% |
| MuSiQue | 56.20% → 66.667% | 30.20% → 41.20% | 59.783% / 30.50% |
| 2Wiki | 81.575% → 86.625% | 59.90% → 68.90% | 89.275% / 73.90% |

HotpotQA 中，P 需要扩到 10 段，证据覆盖才略高于 H 的 5 段。2Wiki 中，即使 P 扩到 10 段，仍低于 H 的 5 段。

**不能将 Top-5 检索指标重算，冒充 Top-5 reader 的 QA 指标。** P 当前答案仍是在原运行协议下生成的，Top-5 QA 需要另行受控运行。

## 7. 回答质量：既有结果怎样解释？

### 7.1 已发布指标

| 数据集 | P EM（记录指向Top10） | H EM（Top5） | EM 差值 | P 已发布 F1 | H 已发布 F1 |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 59.00% | 57.50% | +1.50 pp | 73.108% | 70.877% |
| MuSiQue | 28.70% | 27.10% | +1.60 pp | 39.705% | 34.729% |
| 2Wiki | 52.50% | 57.00% | −4.50 pp | 60.195% | 63.829% |

P 前两个数据集只有小幅 EM 优势，而这些结果还带有更多段落、不同输出协议的混杂。

### 7.2 F1 评分口径确实有差异

H evaluator 的标准化逻辑是删掉 ASCII 标点，再移除冠词、规范空白。P 已发布逐题 F1 则 3,000/3,000 都可由“ASCII 标点替换为空格”的口径复现。

例如 `207.77 million` 对 `6 million`：
- 删除标点：`20777 million`，F1=0.5。
- 标点换空格：`207 77 million`，F1=0.4。

统一使用 H 的“删除标点”口径，保持原答案不变：

| 数据集 | P 统一后 F1 | H 统一后 F1 |
|---|---:|---:|
| HotpotQA | 72.803% | 70.877% |
| MuSiQue | 39.396% | 34.729% |
| 2Wiki | 60.036% | 63.829% |

EM 逐题核验与两边已发布结果全部一致。F1 口径差异存在，但不是当前系统表现差异的唯一或主要解释。

### 7.3 小幅 EM 优势没有形成稳健证据

对相同问题的二元 EM 做双侧 exact McNemar 检验，仅作为现有运行的描述性配对检查：

| 数据集 | 仅P正确 | 仅H正确 | p值 |
|---|---:|---:|---:|
| HotpotQA | 86 | 71 | 0.264 |
| MuSiQue | 125 | 109 | 0.327 |
| 2Wiki | 111 | 156 | 0.00697 |

前两个数据集的小幅差值没有在该检验下显示统计显著优势；2Wiki 当前结果倾向 H。此处不是多次独立运行、没有消除预算混杂，也不将 p 值解读为算法因果结论。

## 8. 为什么“精筛”没有明显优势？

以下区分已观察事实与待验证解释。

### 8.1 当前命题并不是原生高质量命题抽取产物【已核验】

前一份 [索引分析](PropRAG_vs_HippoRAG.md) 已核验：当前实验中 107,905/108,137、111,787/111,941、56,304/56,576 个命题精确对应来源三元组文本拼接。

因此，当前实验并未充分测试“原生 LLM 抽取、更完整的命题语义”这项设计。路径搜索很大程度上是在文本化 triples 上运行。

### 8.2 它筛的是“语义相似”，不是“推理正确”【机制事实】

例如实际 MuSiQue 样本 `2hop__431934_30351` 问：

> Who did Hayek work for after being hired by the author of Human Action?

结果路径中有：

```text
Friedrich Hayek was hired by Ludwig von Mises.
  → Friedrich Hayek published The Sensory Order.
  → Friedrich Hayek has work on entrepreneurial adaptation.
```

路径通过同一个 `Friedrich Hayek` 实体相连，也具有相关主题，但后两句并不直接补齐“受聘后为谁工作”的必要关系。**实体相连 + 向量相似，不能自动保证回答所需的关系链被补齐。**

### 8.3 三跳搜索不代表最后选中的就是三跳推理【已核验】

每题均有 `concatenate_score`，说明精筛不是完全没有运行。保存结果中，最高分路径仍是单命题的题数：

| 数据集 | 最高分路径为单命题 | 比例 |
|---|---:|---:|
| HotpotQA | 357/1000 | 35.7% |
| MuSiQue | 293/1000 | 29.3% |
| 2Wiki | 420/1000 | 42.0% |

`find_paths` 最后混合不同长度路径的相似度分数排序；它没有强制多跳路径必须被优先使用。这不一定是错误，但会削弱“配置了三跳就必然发挥多跳优势”的推断。

### 8.4 粗筛与 beam 会形成候选瓶颈【待验证解释】

- 第二阶段仅在首轮 PPR Top-50 对应的命题内搜索；若关键桥接证据已在外部，精筛无法恢复。
- beam width=4 可能较早剪掉初始相似度低、但对后续推理关键的路径。
- 全图首轮长度为 1，初始阶段并没有完整多跳路径来补救困难桥接。

这些是机制可能导致的召回瓶颈；现有 trace 没保存首轮 Top-50 与全部被剪候选，因此不能证明具体多少失败题由它们造成。

### 8.5 路径实体注入 PPR 可能稀释细粒度关系【待验证解释】

筛出来的是命题路径，但最终传播主要使用实体权重。共享热门实体的无关段落也可能被带入；路径中的顺序、谓词方向和条件没有被 PPR 完整保留。

这也是“路径看着不错，但最终段落排名未改善”的可能原因，需要消融或更完整 trace 验证。

## 9. 为什么时延看起来好很多？不能全归功于检索

| 数据集 | P 平均单题 wall seconds | H 平均单题 latency seconds | P 平均输出tokens | H 平均输出tokens | H finish_reason=length |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 3.60 | 14.62 | 7.429 | 219.018 | 39/1000 |
| MuSiQue | 4.58 | 29.62 | 22.738 | 783.673 | 295/1000 |
| 2Wiki | 4.21 | 13.62 | 7.855 | 428.554 | 117/1000 |

这些是不同运行协议记录的单题端到端时间，不是检索耗时的受控比较，也不是各自整轮任务 makespan。

H 的原生 reader 要求 `Thought:` 推理后再输出 `Answer:`，并使用 few-shot 示例。H QA 解析代码在缺少 `Answer:` 时回退为整段输出，因此截断/长输出会同时降低 F1、拉长时延。P 记录中的回答通常短得多，实际 prompt 无法直接复核。

例如 MuSiQue 中 H 有 295 题因 length 结束；这些题平均 F1 约 0.00572。该现象不能证明所有截断题换一个 reader 就能答对，但提示当前 reader 协议是明显混杂因素。

P item 没保存 finish_reason，不能把它视作已证明零截断。

### HippoRAG 的 llm_calls 也不是完整请求总数

H runner 的 `install_usage_hook` 只包装 `qa_llm.infer`；`DSPyFilter` 更早初始化时已经保存 `extraction_llm.infer` 的绑定引用，因此 filter 请求不会经过后来安装的计数 wrapper。

只读检查 H 的 SQLite cache：

| 数据集 | cache唯一记录数 | 包含 fact_after_filter 标记的记录数 |
|---|---:|---:|
| HotpotQA | 2000 | 1000 |
| MuSiQue | 1996 | 998 |
| 2Wiki | 2000 | 1000 |

这支持运行中存在额外事实过滤调用。cache 唯一记录数不等于精确 API 请求次数，但已足以说明 published `llm_calls=1000` 不能被解释为“过滤+回答总共只调用1000次”。

移除在线 filter 的确是 PropRAG 的潜在效率优势，但目前还混入了不同 reader 输出长度，缺少单独 retrieval-only 计时，不能量化纯检索收益。

## 10. 下一步怎样做最小公平比较

优先顺序建议：

1. **固定 reader 协议与预算。** 两边使用完全相同 system/user 模板、简短答案要求、解析器、max_tokens 与 thinking 设置。
2. **先固定 Top-5。** P 使用当前最终排名前 5，H 也前 5；另设两边 Top-10 条件，避免只让一边扩上下文。
3. **固定评分代码。** 同一 normalize、EM/F1、Gold evidence 匹配规则。
4. **分离计时。** retrieval-only、reader generation 分开；记录 embedding 请求和 filter 请求，别只计 reader。
5. **如需判断算法贡献，统一上游抽取来源。** 可以做同来源 triples 的 H 与 triples-text P 对比，并单独列出原生命题抽取的 P；不要混成同一实验。
6. **先补齐请求可追溯性。** 保存最终 context IDs、完整 passage 数、token 数、prompt hash、finish_reason、实际 reader 参数、首轮 Top-50 与最终路径。

本次没有执行以上推理实验，未修改索引或生成结果。

## 11. 最终判断

> 当前结果不是“同样 Top-5 条件下 PropRAG 没提升”，而是“PropRAG 记录指向 Top-10、且 reader 协议不同，仍只在两项 EM 上小幅领先，在 2Wiki 落后；统一到 Top-5 后，其检索证据覆盖在三个数据集均不占优”。
>
> 因此应先修正比较协议，再讨论方法优势。现有结果已经足以否定“当前精筛必然带来更好的 Top-5 检索”这一说法，但不足以否定所有原生 PropRAG 配置。

## 附：重算口径与复核检查

- 按 ID 对齐；三个数据集每边 1000 条，没有把目录里的 smoke 数据重复计入。
- P 段落从 `retrieved_passage_keys` 去掉首个 `chunk-` 前缀；H 使用 `retrieved_docs`。
- Gold 使用本地 `experiment/shared/00_1000_query/<dataset>.official_gold_evidence.jsonl` 的 `gold_evidence.evidence`。
- Recall 使用正文精确匹配，不用“标题相同”放宽命中。
- EM/F1 使用小写、ASCII 标点删除、冠词移除、空白规范化；多别名取最大值；F1 使用 token Counter 重叠。
- H 重算 EM/F1 与已发布逐题结果全部一致；P EM 全部一致，P @10 Recall/Full 与已发布结果一致，P F1 差异已在上文解释。
- SQLite 使用 `mode=ro`，不修改 cache；无网络或模型调用。
- 缺失证据：P 实验 runner/完整请求、H 已封存索引实体文件原路径、两边历史模型权重指纹、分阶段 retrieval-only 时间。
