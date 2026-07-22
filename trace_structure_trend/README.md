# 推理轨迹研究趋势

本目录统计以**已经生成的自然语言 reasoning trace**或与其 step 对齐的表示为主要分析对象的原始研究，截止日期为 2026-06-30。检索阶段获得 2,300 条 arXiv 候选，经标题、摘要和必要的方法细节核验后保留 75 篇。

![半年论文数量趋势](trace_structure_research_trend.png)

图中的淡色柱表示每半年的纳入论文数，深蓝曲线是这些半年计数的保形平滑趋势。CoT、GRPO 和 DeepSeek-R1 是不计入 75 篇的历史节点；LCoT2Tree、TDA 和 SARL 是论文审计的代表方法。

## 文件

| 文件 | 用途 |
| --- | --- |
| `collect_trace_paper_candidates.py` | 执行高召回率 arXiv 检索并合并候选。 |
| `trace_paper_candidate_pool.csv` | 2,300 条候选及其检索命中信息。 |
| `build_reviewed_trace_corpus.py` | 保存人工核验后的 arXiv ID 与方法类别，并获取权威元数据。 |
| `trace_structure_trend_data.csv` | 最终纳入的 75 篇论文。 |
| `generate_trace_structure_trend.py` | 校验语料并生成单栏趋势图和清单。 |
| `trace_structure_research_trend.pdf` | 论文使用的矢量图。 |
| `trace_structure_research_trend.png` | GitHub 与快速预览使用的位图。 |
| `trace_structure_research_trend_manifest.json` | 纳入标准、分类计数、检索协议和文件 SHA256。 |

## 复现

在项目根目录执行：

```bash
uv sync
uv run python trace_structure_trend/generate_trace_structure_trend.py --check
```

重新执行在线检索和元数据构建：

```bash
uv run python trace_structure_trend/collect_trace_paper_candidates.py
uv run python trace_structure_trend/build_reviewed_trace_corpus.py
```

在线检索结果会随 arXiv 更新；最终语料的人工纳入列表固定在 `build_reviewed_trace_corpus.py` 的 `REVIEWED` 映射中。
