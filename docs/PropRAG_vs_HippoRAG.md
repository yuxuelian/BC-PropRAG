# 当前 PropRAG 相对 HippoRAG 的改造与索引构建速度分析

## 1. 结论先行

当前项目是 `/home/kaibo/PropRAG`，对照项目为 `/home/kaibo/DCF-RAG/baseline/HippoRAG`。

**方法上的核心改造，是将“三元组事实召回 + 在线 LLM 事实过滤”改为“命题表示 + 实体连接的 beam 路径搜索”，再将路径实体信号交给 PPR 排序。** 它没有取消 PPR，也不是单纯换了一种向量库。

**至于当前实验的 index 为什么构建很快，最直接的证据不是原生抽取算法更快，而是：当前实验几乎完全复用了其他实验已经生成的 OpenIE 结果，且绝大多数命题可以直接由来源三元组文本化得到。** 如果拿这个过程与 HippoRAG 从原始文本开始进行 NER、三元组抽取的过程相比，就把此前已经支付的 LLM 抽取成本排除在 PropRAG 计时之外了。

需要分别看待两个层面：

| 层面 | 实际变化 | 可以支持的结论 |
|---|---|---|
| 原生方法 | 三元组表示换成命题；在线 LLM 过滤换成 beam search；引入聚焦子图搜索 | 属于检索表示与路径选择机制的改造，能减少检索阶段生成式 LLM 调用 |
| 当前实验索引 | 复用既有 OpenIE；大量命题为三元组文本化；使用本地 BGE-M3 | 当前构建主要是在已有抽取结果之上生成向量和图，不等于从零原生建库 |
| 实测速度 | 未找到能够配对的两边分阶段建库计时 | 不能据此给出可靠的加速倍数，也不能断言原生 PropRAG 冷启动必然更快 |

> 本文基于代码与已有文件的静态核验，不执行模型推理、不重建索引、不新增性能实验。这里的“优化”包括方法改造与工程复用，不预设所有改动都能提高准确率或速度。

## 2. 核验范围与版本

- PropRAG HEAD：`3ec103488abd5589e569ee0fdd6e0c7067e5b783`。
- 指定 HippoRAG HEAD：`b033f1ffb3ed646254d0cd756af658faa7ac1d67`。
- 方法依据：两个目录当前的 `src/` 实现；不将 `.bak` 当作生效代码。
- 实验依据：PropRAG 的 `experiment/shared/02_indexs/<dataset>/index_build_report.json`、实际 OpenIE 文件、`SEALED.json`，以及 HippoRAG 已有运行 manifest。
- 实验目录属于当前工作树的未跟踪产物；可作为本机运行记录，但不等于相应 HEAD 中的可复现构建脚本。
- HippoRAG 对照目录已有一致性校验、来源跟踪、增量更新等工程扩展，不能将它简单视作未经修改的上游版本。

## 3. 整体流程对比

### 3.1 原生 HippoRAG

```text
原始文档
  → 文本预处理/分块
  → NER
  → 基于 NER 的三元组抽取
  → passage / entity / fact 三类向量
  → entity—entity 事实边 + passage—entity 边 + entity 同义边

问题
  → query—fact 稠密召回
  → DSPyFilter 调用 LLM 过滤事实
  → 将事实实体与 passage 稠密分数注入 PPR
  → passage 排名
  → reader LLM 回答
```

依据：`HippoRAG.py:index`、`retrieve`、`rerank_facts`、`graph_search_with_fact_entities`，以及 `rerank.py:DSPyFilter`。

### 3.2 原生 PropRAG

```text
原始文档
  → NER
  → 基于 NER 的命题抽取（默认不再抽取 triples）
  → passage / entity / proposition 三类向量
  → 命题内 entity 两两连边 + passage—entity 边 + entity 同义边
  → proposition→entities / proposition→passages 等图外映射

问题
  → 命题相似度与初步路径选择
  → 路径实体信号 + passage 稠密分数
  → 全图 PPR
  → 取 Top-50 passages，形成聚焦子图和候选命题集
  → 子图约束下多跳 beam search
  → 子图 PPR，合并最终 passage 分数
  → reader LLM 回答
```

依据：`src/proprag/PropRAG.py:index`、`prepare_retrieval_objects`、`graph_search_with_proposition_entities`。

**重要：proposition 通常不是这里的 igraph 节点。** `add_new_nodes` 加入的是 entity 和 passage；命题路径通过图外映射与实体邻接关系组织。不能描述成“增加命题节点后直接在三层图上游走”。

## 4. 相对 HippoRAG 做了哪些改造

### 4.1 知识单元：三元组事实 → 自然语言命题

HippoRAG 编码 `str(fact)`，PropRAG 编码 `prop['text']`，并给命题保存相关实体列表。

原生命题抽取的目标是得到较完整、可独立理解的语义单元，相比固定的 subject–predicate–object 结构，可以承载更丰富的修饰、条件与上下文。它也使路径评分能够直接比较“问题”和“多个命题组成的文本/向量”。

**边界：**这是表示能力的变化，不是已经证实的准确率提升；当前实验大量使用三元组文本化命题，不能将原生命题抽取的全部语义优势直接归到这份实验索引上。

依据：
- PropRAG：`PropRAG.py:index`；`information_extraction/proposition_extraction.py:extract_propositions`。
- HippoRAG：`HippoRAG.py:index`。

### 4.2 证据选择：LLM 事实过滤 → 向量驱动的路径搜索

指定 HippoRAG 的常规检索路径会执行 `rerank_facts`，其 `DSPyFilter` 调用 `extraction_llm.infer` 判断候选事实。

PropRAG 的路径搜索通过共享实体、同义实体扩展命题，用 query 与路径组合表示的相似度进行选择，不需要生成式 LLM 为每次路径选择作判断。

主要收益：
- 移除检索事实过滤环节的生成式 LLM 请求与输出解析。
- 可以输出显式命题路径，便于检查多跳证据怎样连接。
- 用 beam width 和 max path length 限制路径扩展规模。

**边界：**LLM-free 指路径搜索不使用生成式 LLM，不代表完全不调用模型。问题编码、部分候选路径拼接重编码仍使用 embedding model，最后回答仍使用 reader LLM。该变化主要解释**在线检索**成本，不直接解释**离线 index 构建**时间。

依据：`graph_beam_search.py:find_paths`、`batch_score_paths`；HippoRAG 的 `rerank.py:DSPyFilter.llm_call`。

### 4.3 搜索范围：全图粗筛 → Top-50 聚焦子图精搜

当前 `retrieve` 固定调用 `graph_search_with_proposition_entities(..., two_stage_processing=True, focus_top_k=50)`。

实际流程为：
1. 初步选择命题及实体，在全图上运行 PPR。
2. 用排名前 50 的 passages 及其邻接实体生成诱导子图。
3. 在这些 passages 对应的候选命题范围内执行更深的 beam search。
4. 在子图上再次运行 PPR，更新最终 passage 排名。

这样将深层路径搜索限制在局部证据集合中，避免在全体命题上做同等深度扩展。但它仍包含全图 PPR，且多做一次子图搜索/PPR，因此不能不经测试就断言所有 query 都更快。

实现细节：初始 `BeamSearchPathFinder` 使用 `beam_width=200`、`max_path_length=1`、`embedding_combination='average'`；聚焦阶段再切换到配置中的 beam width、路径长度及 second-stage filter 参数。不能把配置中的 `max_path_length=3` 理解为全图第一阶段也执行三跳。

### 4.4 路径评分：廉价组合先筛，少量候选重编码

`graph_beam_search.py` 支持 average、weighted_average、max_pool、concatenate 等路径表示。实际初始化使用 average；聚焦阶段可对 Top-K 候选使用 concatenate 重新编码。

其思路是：
- 优先复用单命题 embedding，通过向量运算批量计算路径分数。
- 仅对筛出的少量路径拼接文本并重新编码。
- 使用同义实体、连接命题等缓存减少搜索期间重复查找。

这属于在线搜索的计算组织方式。`second_stage_filter_k=40` 意味着仍可能有额外 embedding 请求；不能表述成“检索完全只读索引、不做任何模型调用”。

### 4.5 图结构：三元组端点边 → 命题实体共现边

HippoRAG 用三元组 subject/object 建事实边；PropRAG 将同一命题中的实体两两连接，再保留 passage—entity 边与实体同义边。

优势是命题内多实体可以参与连接，不必只依赖三元组两端；代价是一个含 m 个实体的命题需要生成 O(m²) 个实体对。图不一定更小或构建更快。

当前实验多数命题由三元组生成，因而实体连接也可能接近原有端点关系。不能将其描述成从头构建了高语义密度的多实体命题图。

### 4.6 继承的能力，不应误记成独有优化

以下能力两边都具备：
- passage、entity、知识单元三类 embedding store。
- 按文本哈希去重，只编码缺失字符串。
- 复用已有 OpenIE 结果。
- 加载已有图；无新 passage 时跳过部分图构建。
- 同义实体 KNN 建边。
- passage 稠密信号与 PPR 排序结合。

因此，“有缓存”“支持向量去重”“使用批处理”“不用重复编码全部文本”本身不是 PropRAG 相对该 HippoRAG 独有的优势。

## 5. 当前实验索引实际是怎样构建的

### 5.1 既有抽取结果覆盖率超过 99.9%

PropRAG 三个 `index_build_report.json` 的记录如下：

| 数据集 | corpus passages | 复用来源 OpenIE 的 passages | 复用率 | 命题条数（去重前） | fallback proposition passages |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 9,809 | 9,800 | 99.908% | 108,137 | 232 |
| MuSiQue | 11,753 | 11,746 | 99.940% | 111,941 | 154 |
| 2Wiki | 6,313 | 6,311 | 99.968% | 56,576 | 272 |

来源均指向：

```text
/home/kaibo/DCF-RAG/DCF-RAG/experiment/shared/02_indexs/<dataset>/
  openie_results_ner_gemma-4-E4B-it-AWQ-INT4.json
```

实际生成的 PropRAG 文件为：

```text
/home/kaibo/PropRAG/experiment/shared/02_indexs/<dataset>/
  openie_results_prop_rag_shared.json
```

**fallback passage 数不能理解为“需要新增 LLM 抽取的 passage 数”。** 它大于未覆盖 passage 数，可能包含已覆盖但没有可用三元组的段落；本次未找到生成这些实验文件的构建脚本，不能仅凭字段名推断 fallback 的精确算法。

### 5.2 绝大多数命题可直接对应到三元组文本拼接

本次对实际文件做了纯 Python、无模型调用的检查：对每个 passage 查找来源三元组，判断命题文本是否精确等于：

```python
" ".join(triple) + "."
```

结果：

| 数据集 | 精确匹配来源三元组文本化的命题 | 全部命题 | 其余命题 |
|---|---:|---:|---:|
| HotpotQA | 107,905 | 108,137 | 232 |
| MuSiQue | 111,787 | 111,941 | 154 |
| 2Wiki | 56,304 | 56,576 | 272 |

例如，来源三元组 `["China Daily", "is controlled by", "CCP"]` 可以对应命题 `China Daily is controlled by CCP.`。

这是一项很强的产物层面证据：**当前实验几乎全部命题可以通过已有三元组的确定性文本转换得到，不需要重新进行原生命题 LLM 抽取。** 由于未找到对应构建脚本，这里不对具体构建调用次数或 fallback 处理作超出证据的断言。

因此，该实验更准确的描述是：

> 基于复用 OpenIE/三元组文本化命题的 PropRAG 路径检索运行，而不是从零运行原生 EnhancedOpenIE 的命题抽取流程。

### 5.3 模型目录名不等于实际抽取模型

当前索引子目录名是 `Qwen3.5-9B-AWQ-4bit_bge-m3`，但构建报告明确记录来源 OpenIE 是 `gemma-4-E4B-it-AWQ-INT4` 的结果。

不能仅凭目录名认为“Qwen3.5-9B 此次重新抽取了所有命题”。已有运行 manifest 另将 Qwen 标记为 generation model。

### 5.4 当前索引已被封存，后续运行不是重新建库

三个数据集目录均存在 `SEALED.json`。以 MuSiQue 为例，它记录 `sealed=true`，并列出 passage/entity/proposition parquet、GraphML 和生成 OpenIE 的哈希。

构建报告内保留的 `sealed=false` 是构建阶段字段，不宜据此否定后续封存记录。已有 full-all 运行 manifest 引用了这些封存文件指纹，拓扑为单数据集共享只读索引、worker 独立 beam search/client。

如果看到的是这些后续运行启动很快，首先应区分**读取封存索引**与**重新构建索引**。

## 6. 为什么 index 看起来比 HippoRAG 快很多

### 6.1 首要原因：抽取成本已经在上游支付

从零建库的耗时可以拆为：

```text
T_cold = T_预处理 + T_NER + T_知识抽取
       + T_三类向量编码 + T_同义实体KNN + T_图构建与落盘
```

当前复用产物的构建更接近：

```text
T_reuse = T_读取已有OpenIE + T_三元组转命题/兜底处理
        + T_缺失向量编码 + T_同义实体KNN + T_图构建与落盘
```

若已有向量和图也被复用，还会进一步接近加载与一致性检查。

NER 与知识抽取通常涉及大量 LLM 请求、输出 token 和失败重试；复用结果避免重复执行这些阶段，有充分理由带来很大时间差。但本次缺少分阶段计时，不能量化它们对总加速的占比。

**它是工程复用收益，不是从零建库算法消除了原本的抽取复杂度。** 与 HippoRAG 冷启动比较时，应把来源 OpenIE 的生成成本计入 PropRAG 的端到端成本，或让两边同时复用相同来源结果。

### 6.2 原生 PropRAG 并没有把两次 LLM 调用压缩成一次

代码事实：

- HippoRAG：NER → triple extraction，通常每段两阶段。
- PropRAG：NER → proposition extraction，通常每段两阶段。
- PropRAG 默认 `skip_triples=True`，只是没有在命题抽取后再做第三阶段 triple extraction。

所以不能说“HippoRAG 要抽实体和三元组两次，而 PropRAG 只抽命题一次”。命题还可能包含更长文本，实际输出 token 未必更少。

### 6.3 并发差异存在，但不能当作当前复用实验的主解释

原生 PropRAG 的 NER 与命题批处理均硬编码 `max_workers=300`；指定 HippoRAG 的 `openie_max_workers` 默认是 8，已有运行配置也记录 8。

若双方确实都执行在线冷抽取，且服务能承受高并发，PropRAG 的客户端请求调度可能更激进。可是：

- 300/8 只是客户端线程上限之比，不是实测加速倍数。
- 服务端吞吐、并发槽位、限流和输出 token 才决定有效吞吐。
- 300 并发也可能增加排队、错误与重试。
- 当前实验主要复用抽取产物，不能靠抽取线程数解释其复用建库时间。

### 6.4 BGE-M3 与 top-k=16 是实际配置，但两边相同

PropRAG 原始 `main.py` 默认 NV-Embed-v2；实际实验构建报告记录的是：

- 本地 embedding endpoint：`http://127.0.0.1:12001/v1`。
- 模型：`bge-m3`，1024 维，normalized=true。
- synonymy edge top-k：16，threshold：0.8。

但指定 HippoRAG 已有 `native_hipporag2_top5/musique/run-manifest.json` 也记录 BGE-M3、同一 endpoint、top-k=16；其 embedding batch size 为 64。

因此：
- 不能用“PropRAG 用轻量 BGE、HippoRAG 用 NV-Embed”解释这份实际运行记录。
- 不能用“PropRAG top-k=16、HippoRAG top-k=2047”解释这份实际运行记录。
- 若用户观察的是另一轮建库，仍需查看那一轮实际配置。

即使 top-k 从 2047 降至 16，也主要减少 top-k 保留、后处理及候选规模；当前同义 KNN 仍做分块稠密相似度计算，并不因此变成近似 O(Ek) 搜索。

### 6.5 图与向量数量并不保证更少

PropRAG 仍编码 passage/entity/proposition 三类文本，不是取消了事实向量后只剩两类。实际命题数在数万到十余万条；编码量还取决于去重后的文本数量及 token 长度。

两边的同义边流程仍需比较实体向量；冷构建的主要稠密计算可近似看作 O(E²d)，其中 E 为实体数、d 为向量维度。PropRAG 命题内两两连边还可能增加建边开销。

此外，指定 HippoRAG 已实现仅用新增实体作为 KNN query 对全部实体检索的增量优化；PropRAG 当前 `add_synonymy_edges` 仍以全部实体同时作为 query 和 key。不能把“增量建图更省”笼统归为 PropRAG 优势。

## 7. 不能从当前证据推出的结论

1. **不能给出可靠的“快 X 倍”。** PropRAG 构建报告没有 elapsed_seconds 或分阶段耗时；HippoRAG 已有运行 manifest 指向 `/home/kaibo/BottleneckRAG/HippoRAG/...`，该路径在本次检查时不存在，无法取得对应建库计时。
2. **不能拿 DCF-RAG 的时间冒充 HippoRAG 时间。** 来源目录存在 DCF-RAG 的 `index_build_report.json`，但它不是本次指定 HippoRAG 的建库报告。
3. **不能说 PPR 被删除。** 当前 PropRAG 常规 retrieve 实际执行全图 PPR 和聚焦子图 PPR。
4. **不能把 beam search 当成建库加速原因。** 它主要工作在在线检索阶段。
5. **不能说三元组抽取成本已彻底消失。** 当前实验直接复用已有 triples；成本被前移到来源实验。
6. **不能仅凭 README 的效果声明确认本机实验更准。** 本次未做同样本准确率比较。
7. **不能把缓存宽松当成纯性能优势。** PropRAG OpenIE 主要按文件名与 passage hash 复用；指定 HippoRAG 还检查模型、prompt schema、producer 等 provenance。旧产物可能因兼容性校验而不能直接复用，这涉及正确性和可追溯性，不只是速度。

另一个实现注意点：PropRAG 的 `utils/embed_utils.py:retrieve_knn` 用循环变量 `j` 做 `[:j]` 截断；当全部候选都超过阈值时，会少保留最后一个候选。这属于边界实现风险，不应解释成合理的剪枝优化。本次只记录，不修改代码。

## 8. 怎样公平验证真正的加速来源

建议未来将比较拆成三种模式，不要混在一张耗时表里：

| 模式 | 两边统一条件 | 回答的问题 |
|---|---|---|
| 冷启动端到端 | 原始 corpus、无 OpenIE/向量/图缓存；相同 LLM 与 embedding 服务、相同资源预算 | 原生完整建库谁更快 |
| 复用抽取结果后建库 | 相同 corpus、相同来源 OpenIE；无派生向量/图缓存；记录命题转换策略 | 向量与图构建谁更快 |
| 热启动只读加载 | 两边均加载封存索引 | 服务启动/索引加载谁更快 |

至少记录：
- corpus hash、passage 数、去重 entity/fact/proposition 数、实际编码 token 数。
- 代码 commit、实际抽取模型与 producer、命题是原生抽取还是三元组转换。
- 新请求数、cache hit、retry、输入/输出 token、客户端并发与服务端并发。
- NER、知识抽取、三类 embedding、KNN、建图、落盘、加载的独立 wall time。
- CPU/GPU/RAM 峰值；KNN 实际 query/key 数、向量维度与 top-k。
- 如果改变原生命题抽取或同义边参数，还需单独检验检索质量，避免把减少工作量直接等同于无损优化。

本次没有执行这些实验。

## 9. 一句话归纳

> **PropRAG 的真正方法改造是“命题表示 + 无生成式 LLM 的路径选择 + 聚焦子图搜索”，而当前实验 index 构建快的最强证据是“复用了几乎全部已有 OpenIE，并将三元组直接转为命题文本”；两者不能混为同一个算法加速结论。**

## 附录：主要证据位置

### PropRAG 源码（相对 `/home/kaibo/PropRAG`）

| 文件/函数 | 核验内容 |
|---|---|
| `README.md` | 改编自 HippoRAG；提供预抽取数据 |
| `src/proprag/PropRAG.py:index` | 三类向量；读取已有 OpenIE；命题映射与建图 |
| `src/proprag/PropRAG.py:load_existing_openie` | 文件与 passage hash 复用 |
| `src/proprag/PropRAG.py:add_proposition_edges_with_entity_connections` | 命题内实体两两连边 |
| `src/proprag/PropRAG.py:add_new_nodes` | 实际加入 entity/passage 节点 |
| `src/proprag/PropRAG.py:add_synonymy_edges` | 全实体 KNN |
| `src/proprag/PropRAG.py:prepare_retrieval_objects` | 初始 beam width=200、path length=1、average |
| `src/proprag/PropRAG.py:retrieve`、`graph_search_with_proposition_entities` | Top-50 聚焦子图与两阶段 PPR |
| `src/proprag/information_extraction/enhanced_openie.py:batch_openie` | NER + 命题；默认 skip_triples；300 workers |
| `src/proprag/information_extraction/proposition_extraction.py` | 原生命题 LLM 抽取与重试 |
| `src/proprag/graph_beam_search.py` | 路径扩展、批量评分与候选重编码 |
| `src/proprag/embedding_store.py:insert_strings` | 哈希去重与缺失向量编码 |
| `src/proprag/utils/embed_utils.py:retrieve_knn` | 分块稠密 KNN 与截断边界 |

### HippoRAG 源码（相对 `/home/kaibo/DCF-RAG/baseline/HippoRAG`）

- `src/hipporag/HippoRAG.py:index`、`add_fact_edges`、`add_synonymy_edges`、`rerank_facts`、`run_ppr`。
- `src/hipporag/HippoRAG.py:_validate_or_create_index_manifest`、`_validate_openie_provenance`：索引与来源一致性约束。
- `src/hipporag/information_extraction/openie_openai.py:batch_openie`：NER + triples 两阶段。
- `src/hipporag/rerank.py:DSPyFilter`：在线 LLM 事实过滤。
- `src/hipporag/utils/config_utils.py`：OpenIE 默认并发 8。

### 本机实验产物

- `/home/kaibo/PropRAG/experiment/shared/02_indexs/{hotpotqa,musique,two_wiki}/index_build_report.json`。
- 同目录 `openie_results_prop_rag_shared.json`、`SEALED.json`。
- `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/full-all-C1/musique/run-manifest.json`。
- `/home/kaibo/DCF-RAG/baseline/HippoRAG/experiment/experiment_results/hipporag_baseline/native_hipporag2_top5/musique/run-manifest.json`。
- `/home/kaibo/DCF-RAG/DCF-RAG/experiment/shared/02_indexs/{hotpotqa,musique,two_wiki}/openie_results_ner_gemma-4-E4B-it-AWQ-INT4.json`：命题文本匹配检查的来源。
