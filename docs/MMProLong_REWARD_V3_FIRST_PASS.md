# MMProLong Hybrid Reward v3 与首次规则筛选

2026-12-21　[独立实现](../training/mmprolong_grpo/) · [CPU 复现命令](../training/mmprolong_grpo/README.md) · [最终统计](../output/mmprolong_grpo/rule_v3_20261221/release/summary.json)

**训练分区有 41,063 道候选，覆盖 25,604 份文档。** [候选题及结构化参考](../output/mmprolong_grpo/rule_v3_20261221/release/train_candidates.jsonl) 和 [55,547 张去重页清单](../output/mmprolong_grpo/rule_v3_20261221/release/train_pages.jsonl) 可用于规划 OCR。只使用 `release/` 里的筛选结果。外层 `screen/` 和 `final/screen/` 是规则调整前的中间结果。

| 全库分流 | 数量 | 含义 |
|---|---:|---|
| [候选](../output/mmprolong_grpo/rule_v3_20261221/release/candidate.jsonl) | 45,616 | 训练 41,063、开发 2,302、盲测候选 2,251，按文档组划分 |
| [待复核](../output/mmprolong_grpo/rule_v3_20261221/release/review.jsonl) | 44,594 | 含跨页复合回答、顺序与单位歧义、疑似题干自足、文档风险等 |
| [排除](../output/mmprolong_grpo/rule_v3_20261221/release/exclude.jsonl) | 346 | 235 道文本异常，95 道邮箱答案，16 道整页预算超限 |
| 合计 | 90,556 | 已核对全部 qid、文件哈希、页面集合和分区，37,088 个文档组无跨区交集 |

| 原始任务 | 训练候选 |
|---|---:|
| single | 17,739 |
| reasoning | 14,053 |
| multi_local | 1,536 |
| multi_distributed | 258 |
| 原生不可答 | 7,477 |

**主要偏差是跨页综合题损失大。** 训练分区有 9,028 道可答题标注多张证据页，其中包括数值计算等任务。标签为 multi_distributed 的仅 258 道。另从待复核区选出 [2,539 道扁平列表](../output/mmprolong_grpo/rule_v3_20261221/distributed_review/flat_list.jsonl) 和 [7,282 道短字符串](../output/mmprolong_grpo/rule_v3_20261221/distributed_review/short_string.jsonl)。均来自训练分区，2–4 页、原始参考 ≤96 tokens。建议优先核对列表的角色和顺序，再拆分短字符串。两份队列均未计入候选。

**已验证的范围**　45,616 条候选均按 v5c 包装并通过独立 v3 满分自测。3,687 道位置相关题交换不同槽位后降分，5,726 道无序题倒序不降分且追加重复答案会降分。另有 5 道位置题所有槽位同值，无可交换的不同值。50 项 CPU 单测与本机 ms-swift CPU 插件测试通过。现有 DocScope 评分代码和注册入口未修改。

**限制**　沿用 [先前外部重叠审计](MMProLong_REASONER_RL_AUDIT_20261221.md#sec-9) 所对应的同一版标注，已复查内部同源组、近似标题和已知示例。尚未覆盖全库视觉近重复。筛选核验了 WebP 文件头与估算长度，未逐图解码或核验所有证据。自动判定的角色、单位和不可答标签仍需抽查。保留的输入上限为 4 页，长边 1024、8,192 tokens 和 12 图还需加 OCR、crop 后重算。没有构造 T2、执行 GPU 生成、请求真实 Judge 或启动训练。

建议先按题型抽样校准，再决定训练量。训练分区里原生不可答占 18.2%，不建议直接按自然频率全部混训。下一轮重点观察 8 次采样中有内容差异的组占比、纯格式差异的组占比及各类型的误奖和漏奖。
