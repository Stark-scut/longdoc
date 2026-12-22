# MMLongBench-Doc 实验记录

**Reasoner 和完整 Agent 分开比较。** 数值为百分数，差值为百分点。下方分项表的实验编号链接到各次运行的 `merged.txt`。[飞书粘贴版](results.tsv) 保留原表的 13 列，收录 10 号起的编号记录。

## 新旧评测对照

更新于 2026-12-20。两套评测复用同一次生成和原始题目标签。旧协议用 Extract v3 抽取答案后按官方规则计算 ACC 和 F1。新协议用 MMLongBench v1.1 提示词，由冻结的 Qwen3.5-9B 对抽取前的回答评分，单答案按 0 或 1 计分，列表按元素 F1 计分。Judge 列为全题均分。

Δ ACC 和 Δ Judge 分别相对本表未训练基线的同一指标计算，先用未舍入的逐题分求差，再保留两位小数。LoRA-962 和 Full-962 均使用 [checkpoint-458](../output/docscope_grpo_962/pair_20261218_154754_872356/summary.md)。

### Reasoner · 838 道可答题

统一输入完整标注证据页、OCR 和裁剪图。未训练基线使用 Qwen3.5-9B 和 Reasoner v5c。

| 实验 | 训练范围 | 旧 ACC | 旧 F1 | Δ ACC | 新 Judge | Δ Judge |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **未训练 v5c** | — | 60.59 | 60.91 | — | 65.49 | — |
| LoRA-211 | LLM | 61.76 | 61.87 | +1.18 | 67.30 | +1.81 |
| **Full-211** | 全模型 | **64.90** | **65.02** | **+4.31** | **70.56** | **+5.07** |
| Full-211-R2 | 全模型 | 59.61 | 60.33 | −0.98 | 66.10 | +0.61 |
| Hybrid-LoRA-94 | LLM | 59.73 | 59.80 | −0.85 | 64.15 | −1.34 |
| Hybrid-Full-94 | 全模型 | 56.19 | 56.19 | −4.40 | 66.67 | +1.18 |
| P2 Full-211 | LLM | 62.02 | 62.62 | +1.43 | 68.21 | +2.72 |
| P3 Full-211 | LLM + Aligner | 61.39 | 61.46 | +0.80 | 67.62 | +2.12 |
| P4 Full-211 | 全模型，仅 T1 | 57.20 | 57.27 | −3.39 | 62.69 | −2.80 |
| LoRA-598 | LLM | 59.42 | 59.45 | −1.17 | 67.18 | +1.69 |
| Full-598 | LLM | 58.88 | 58.91 | −1.71 | 67.76 | +2.27 |
| LoRA-962 | LLM | 62.72 | 62.80 | +2.14 | 68.08 | +2.59 |
| Full-962 | LLM | 54.10 | 54.13 | −6.49 | 63.26 | −2.23 |

评分明细见[历史 11 组复评](../output/mmlongbench/judge_v11_qwen35_9b_838/full/summary.csv)、[LoRA-962](../output/docscope_grpo_962/pair_20261218_154754_872356/eval/judge/lora_gold/summary.csv) 和 [Full-962](../output/docscope_grpo_962/pair_20261218_154754_872356/eval/judge/full_gold/summary.csv)。

### 完整 Agent · 859 道可答题

统一使用 C8192 控制策略、ColEmbed 检索和 15 轮上限，只替换 Reasoner 权重。P0 使用首次 Full-211 的权重（训练种子 42）。

| 实验 | Reasoner 权重 | 旧 ACC | 旧 F1 | Δ ACC | 新 Judge | Δ Judge |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **未训练 C8192** | Qwen3.5-9B | 57.30 | 57.40 | — | 62.60 | — |
| **P0** | Full-211 | **60.82** | **60.89** | **+3.52** | **66.61** | **+4.01** |
| LoRA-962 | LoRA-LLM | 58.85 | 59.10 | +1.55 | 64.65 | +2.05 |
| Full-962 | Full-LLM | 52.96 | 52.99 | −4.34 | 62.96 | +0.36 |

评分明细见[C8192 与 P0 补评](../output/agent/judge_v11_qwen35_9b_859/summary.md)、[LoRA-962](../output/docscope_grpo_962/pair_20261218_154754_872356/eval/judge/lora_agent/summary.csv) 和 [Full-962](../output/docscope_grpo_962/pair_20261218_154754_872356/eval/judge/full_agent/summary.csv)。C8192 与 P0 在[同一道列表题](../output/agent/judge_v11_qwen35_9b_859/list_count_warnings.csv)上出现覆盖计数告警，按 v1.1 将元素 F1 封顶为 1。两组 DocScope-598 的 [Agent 评测](../output/docscope_grpo_598/eval_296/summary.json)未成功，未列入表中。

### Full-211 复跑与跨页表现（原协议）

| 比较对象 | 未训练基线 | 换用 Full-211 后 | ACC 变化 | 跨页 ACC 变化 |
| --- | --- | --- | ---: | ---: |
| 标注页 Reasoner，种子 42 | 10 · v5c + Extract v3，60.59 | 12 · 64.90 | **+4.31** | 50.69 → 57.62 |
| 标注页 Reasoner，种子 2026 | 10 · v5c + Extract v3，60.59 | 28 · 59.61 | **−0.98** | 50.69 → 50.81 |
| 完整 Agent，859 题 | 22 · C8192，57.30 | 23 · P0，60.82 | **+3.52** | 47.60 → 53.43 |

**读表方法**

- 证据来源依次为 TXT 纯文本、LAY 版面、CHA 图表、TAB 表格、FIG 图片。一题可以有多个来源，不能对五列直接求平均。
- SIN 为单页，MUL 为跨页，UNA 为不可答。新实验仅含可答题，UNA 记为「—」。历史记录中的「—」表示原表未填。
- ACC 含部分分，F1 沿用评测脚本。未评分题按 0 计入总分母，已评数包含得 0 分的题。异常数包含在未评分题内。分数按原始精度计算后展示两位小数。
- [原飞书表格截图](image.png)与文末手录表保留早期实验。下文编号是记录编号，P0、P2、P3、P4 是实验名。

## 1. 标注证据页上的 Reasoner

固定 135 份文档、838 道可答题，含单页 482 题和跨页 356 题。给定标注页、OCR 和裁剪图，跳过检索。10 号的[运行配置](../output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3/run_config.json)直接加载 `Qwen3.5-9B`，使用 [Reasoner v5c](../agent/prompts/reasoner_v5c.txt) 和 [Extract v3](../agent/prompts/extract_v3.txt)。关闭 thinking，两个阶段的输出上限分别为 8192 和 2048 tokens。后续 GRPO 实验只替换 Reasoner 权重，抽取继续使用基座。

| 编号 | 方法 | TXT | LAY | CHA | TAB | FIG | SIN | MUL | UNA | ACC | F1 | 分析 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [10](../output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3/merged.txt) | Reasoner v5c + Extract v3 | 54.10 | 67.71 | 55.67 | 63.21 | 58.02 | 67.90 | 50.69 | — | 60.59 | 60.91 | 已评 776/838 · 12-14 未训练基线，拒答 62 题 |
| [11](../output/mmlongbench/docscope_grpo_211_v5c_extract_v3/lora/merged.txt) | LoRA-211 | 55.19 | 65.69 | 60.21 | 63.47 | 59.20 | 69.39 | 51.43 | — | 61.76 | 61.87 | 已评 789/838 · 12-15 仅语言 LoRA，rank 16 |
| [12](../output/mmlongbench/docscope_grpo_211_v5c_extract_v3/full/merged.txt) | Full-211 | 59.63 | 70.77 | 57.81 | 68.40 | 62.77 | 70.28 | 57.62 | — | 64.90 | 65.02 | 已评 814/838 · 12-15 全模块，T1 + T2，较 10 高 4.31 点 |
| [13](../output/mmlongbench/docscope_grpo_hybrid_lora94_v5c_extract_v3/lora/merged.txt) | Hybrid LoRA-94 | 53.92 | 62.54 | 52.28 | 62.49 | 58.15 | 66.02 | 51.22 | — | 59.73 | 59.80 | 已评 780/838，异常 1 · 12-16 混合奖励，双卡同步待核验 |
| [14](../output/mmlongbench/docscope_grpo_hybrid_full94_v5c_extract_v3/full/merged.txt) | Hybrid Full-94 | 49.01 | 56.51 | 53.23 | 59.48 | 51.97 | 63.14 | 46.78 | — | 56.19 | 56.19 | 已评 770/838 · 12-16 单值输出数组化，保留原始分数 |
| [15](../output/mmlongbench/docscope_grpo_p2_full_llm211_v5c_extract_v3/full/merged.txt) | P2 · LLM | 54.85 | 62.82 | 57.28 | 68.88 | 60.73 | 69.17 | 52.34 | — | 62.02 | 62.62 | 已评 798/838 · 12-17 冻结 ViT 和 Aligner |
| [16](../output/mmlongbench/docscope_grpo_p3_llm_aligner211_v5c_extract_v3/full/merged.txt) | P3 · LLM + Aligner | 56.32 | 67.32 | 51.73 | 67.04 | 60.25 | 67.90 | 52.57 | — | 61.39 | 61.46 | 已评 763/838 · 12-17 冻结 ViT，拒答 75 题 |
| [17](../output/mmlongbench/docscope_grpo_p4_full_t1_211_v5c_extract_v3/full/merged.txt) | P4 · Full T1 | 50.44 | 57.08 | 52.22 | 61.32 | 54.21 | 66.13 | 45.10 | — | 57.20 | 57.27 | 已评 813/838，异常 1 · 12-17 重复完整页，较 12 低 7.70 点 |
| [28](../output/mmlongbench/docscope_grpo_full211_r2_seed2026_v5c_extract_v3/full/merged.txt) | Full-211-R2 | 54.89 | 57.26 | 54.52 | 66.43 | 55.59 | 66.10 | 50.81 | — | 59.61 | 60.33 | 已评 812/838 · 12-17 种子 2026，同 12 输入，低 5.29 点，拒答 26 题 |
| [29](../output/mmlongbench/docscope_grpo_598_lora296_v5c_extract_v3/lora/merged.txt) | DocScope-598 · LoRA-LLM | 54.77 | 59.72 | 57.94 | 62.83 | 55.29 | 65.89 | 50.65 | — | 59.42 | 59.45 | 已评 784/838 · 12-18 ckpt-296，较 10 低 1.17 点，List 34.84 |
| [30](../output/mmlongbench/docscope_grpo_598_full296_v5c_extract_v3/full/merged.txt) | DocScope-598 · Full-LLM | 54.57 | 62.61 | 53.97 | 67.44 | 56.04 | 66.04 | 49.18 | — | 58.88 | 58.91 | 已评 803/838 · 12-18 ckpt-296，较 10 低 1.71 点，List 30.72 |
<!-- results:reasoner -->

### 训练对照

| 实验编号 | 更新范围 | 训练输入 | 每步题数 × 每题采样 | 步数 | 奖励 |
| --- | --- | --- | ---: | ---: | --- |
| 11、12 | 分别为语言 LoRA、全模块 | 111 条完整页 + 100 条同题加候选页 | 1 × 4 | 211 | 数值规则 |
| 13、14 | 分别为语言 LoRA、全模块 | 264 道独立题，含 15 道不可答，另重复采样 112 次 | 4 × 4 | 94 | 规则 + Judge |
| 15、16 | 分别为 LLM、LLM + Aligner | 与 12 同题、同序、同输入 | 1 × 4 | 211 | 数值规则 |
| 17 | 全模块 | 与 12 同题序，100 个加页位置改为重复完整页 | 1 × 4 | 211 | 数值规则 |
| 28 | 全模块 | 与 12 同题、同序、同输入，训练种子 2026 | 1 × 4 | 211 | 数值规则 |
| 29、30 | 分别为语言 LoRA 和语言全参数，冻结 ViT、Aligner | DocScope 598 道独立题，598 条 T1 + 585 条 T2，末尾补 1 条 | 4 × 4 | 296 | 数值、金额与单位规则 v2 |

29、30 号均使用种子 42 和 checkpoint-296。相对 10 号，448 道数值题 ACC 从 60.27% 提高到 62.05% 和 62.50%，149 道列表题却从 46.85% 降至 34.84% 和 30.72%。参见 [DocScope-598 逐题分析](analysis/docscope_grpo_598_20261218.md)。表中只记录原始评测分数。

11–17 号使用种子 42。28 号使用训练种子 2026，数据种子仍为 42。两次 Full-211 的 ACC 相差 5.29 点，平均 62.25%。23 号 Agent 使用 12 号权重，尚未验证更换训练种子后的表现。详见 [Full-211 两次训练对照](analysis/docscope_grpo_full211_r2_20261217.md)。

T1 指完整证据页，T2 指在 T1 上加入一张同文档词法检索候选页。候选页未被标注为证据，仍可能含有用信息。12 对 17 检验了加入候选页和重复原输入的差异，输入总长度也随之改变。13、14 同时改了数据、批次和奖励，不能把分差单独归因于 Judge。详见[四组训练对照](analysis/docscope_grpo_four_runs_20261216.md)和 [P3、P4 逐题分析](analysis/docscope_grpo_p3_p4_20261217.md)。

### 28 号 Full-211-R2 复跑结果

2026-12-17，训练种子 2026，数据种子 42。**ACC 59.61%，F1 60.33%**。838 题中已评 812 题，拒答 26 题，执行错误和待处理均为 0。拒答按 0 分计入总分。见[运行配置](../output/mmlongbench/docscope_grpo_full211_r2_seed2026_v5c_extract_v3/run_config.json)和[评测汇总](../output/mmlongbench/docscope_grpo_full211_r2_seed2026_v5c_extract_v3/full/merged.summary.json)。

| 分组 | 题数 | 10 号基线 ACC | 12 号首次 ACC | 28 号复跑 ACC | 28 − 10 | 28 − 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 838 | 60.59 | 64.90 | 59.61 | −0.98 | −5.29 |
| 单页 | 482 | 67.90 | 70.28 | 66.10 | −1.80 | −4.18 |
| 两页 | 244 | 55.09 | 59.68 | 56.78 | +1.68 | −2.90 |
| 三页及以上 | 112 | 41.09 | 53.13 | 37.83 | −3.26 | −15.30 |
| 整数 | 289 | 53.63 | 59.17 | 51.56 | −2.08 | −7.61 |
| 浮点数 | 159 | 72.33 | 72.96 | 74.84 | +2.52 | +1.89 |
| 字符串 | 241 | 69.67 | 71.77 | 71.54 | +1.87 | −0.23 |
| 列表 | 149 | 46.85 | 56.31 | 39.67 | −7.19 | −16.64 |

与 12 号相比，28 号有 52 题得分更高、684 题相同、102 题更低。按标注证据页条目数分组，三页及以上的题目降幅最大（15.30 点）。按答案类型分组，列表题降幅最大（16.64 点）。两种分组有重叠，降幅不能相加。见[逐题对照](../output/mmlongbench/docscope_grpo_full211_r2_seed2026_v5c_extract_v3/analysis/paired.csv)和[分组结果](../output/mmlongbench/docscope_grpo_full211_r2_seed2026_v5c_extract_v3/analysis/slices.csv)。

## 2. 完整 Agent

859 道可答题，含单页 487 题和跨页 372 题。使用 ColEmbed、初始检索、15 轮上限以及第 15 轮控制器兜底。18 号是最初接入 v5c 的版本。评估训练收益时比较 **22 与 23**，两者使用同一套 C 控制策略，Reasoner 输出上限均为 8192 tokens。

| 编号 | 方法 | TXT | LAY | CHA | TAB | FIG | SIN | MUL | UNA | ACC | F1 | 分析 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [18](../output/agent/cn5_col3_agent4_locator_v2_reasoner_v5c_extract_v3_c24/merged.txt) | Agent · Locator v2 | 52.76 | 51.59 | 53.71 | 63.40 | 50.00 | 65.23 | 44.21 | — | 56.13 | 56.19 | 已评 792/859 · 12-14 首次接入 v5c + Extract v3 |
| [19](../output/agent/cn5_locator_ab_v5c_c24/A/merged.txt) | Agent A | 50.84 | 54.98 | 51.95 | 60.56 | 54.86 | 64.77 | 45.25 | — | 56.31 | 56.38 | 已评 829/859 · 12-14 从首轮提示保留存页和作答轮次 |
| [20](../output/agent/cn5_locator_ab_v5c_c24/B/merged.txt) | Agent B | 51.32 | 54.13 | 53.16 | 60.17 | 50.87 | 64.79 | 44.35 | — | 55.93 | 56.00 | 已评 828/859，异常 1 · 12-14 A + Locator v3 + 未读候选提示 |
| [21](../output/agent/cn5_locator_c_v5c_8192_vs_3072_c24/C3072/merged.txt) | Agent C3072 | 52.74 | 51.73 | 54.33 | 61.91 | 51.32 | 66.19 | 44.23 | — | 56.68 | 56.88 | 已评 829/859 · 12-15 第 13 轮起提示收尾，上限 3072 |
| [22](../output/agent/cn5_locator_c_v5c_8192_vs_3072_c24/C8192/merged.txt) | Agent C8192 | 54.38 | 51.59 | 54.27 | 61.09 | 52.47 | 64.71 | 47.60 | — | 57.30 | 57.40 | 已评 829/859 · 12-15 未训练对照，上限 8192 |
| [23](../output/agent/p0_c8192_full211_cn7_c24/merged.txt) | P0 · C8192 + Full-211 | 55.84 | 59.68 | 56.85 | 66.68 | 54.90 | 66.47 | 53.43 | — | 60.82 | 60.89 | 已评 838/859 · 12-17 换用 12 号权重，较 22 高 3.52 点 |
<!-- results:agent -->

### 证据覆盖

从 859 题中排除空标注 12 题和页码越界 9 题，剩余 838 题。以下列出各阶段覆盖全部标注页的题数。各阶段独立统计，Locator 可以按页号直接读页。最后一列以实际带全标注页请求 Reasoner 的题数为分母，统计最终官方得满分的比例，区别于上表的含部分分 ACC。

| 实验 | 搜全 | 读全 | 存全 | 带全请求 | 带全且满分 | 带全后的满分率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [18 · Agent · Locator v2](../output/agent/cn5_col3_agent4_locator_v2_reasoner_v5c_extract_v3_c24/evidence_coverage.md) | 722 | 651 | 598 | 598 | 372 | 62.21% |
| [19 · Agent A](../output/agent/cn5_locator_ab_v5c_c24/A/evidence_coverage.md) | 720 | 652 | 628 | 628 | 371 | 59.08% |
| [20 · Agent B](../output/agent/cn5_locator_ab_v5c_c24/B/evidence_coverage.md) | 720 | 674 | 645 | 645 | 379 | 58.76% |
| [21 · Agent C3072](../output/agent/cn5_locator_c_v5c_8192_vs_3072_c24/C3072/evidence_coverage.md) | 721 | 646 | 620 | 620 | 375 | 60.48% |
| [22 · Agent C8192](../output/agent/cn5_locator_c_v5c_8192_vs_3072_c24/C8192/evidence_coverage.md) | 719 | 649 | 627 | 627 | 377 | 60.13% |
| [23 · P0 · C8192 + Full-211](../output/agent/p0_c8192_full211_cn7_c24/evidence_coverage.md) | 717 | 644 | 622 | 622 | 402 | 64.63% |

23 相比 22，带全请求少 5 题，带全且满分多 25 题。两组带全的题目集合并不完全相同。详见 [A/B 对照](analysis/agent_locator_ab_v5c_20261214.md)、[C 对照](../output/agent/locator_c_v5c_analysis/report.md)和 [P0 覆盖记录](../output/agent/p0_c8192_full211_cn7_c24/evidence_coverage.md)。

## 3. 同期无训练对照

与 10 号使用相同的 838 道题。24、25 比较 Reasoner 提示词。26、27 使用 DocLens 输入方案，单独比较 OCR 版本。保留各自原始分数，不将离线修复或重算分数混入主表。

| 编号 | 方法 | TXT | LAY | CHA | TAB | FIG | SIN | MUL | UNA | ACC | F1 | 分析 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [24](../output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5a_extract_v3/merged.txt) | Reasoner v5a + Extract v3 | 51.46 | 58.23 | 51.72 | 64.62 | 56.50 | 66.46 | 48.39 | — | 58.78 | 58.96 | 已评 768/838 · 12-14 同批提示词对照 |
| [25](../output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5b_extract_v3/merged.txt) | Reasoner v5b + Extract v3 | 53.47 | 62.68 | 55.74 | 61.15 | 54.63 | 65.87 | 48.72 | — | 58.58 | 58.76 | 已评 776/838 · 12-14 同批提示词对照 |
| [26](../output/mmlongbench/qwen35_gold_doclens_paddle15/merged.txt) | DocLens · PaddleOCR 1.5 | 56.81 | 60.16 | 52.21 | 66.71 | 55.07 | 65.99 | 51.54 | — | 59.85 | 61.54 | 已评 838/838 · 12-14 文档输入对照 |
| [27](../output/mmlongbench/qwen35_gold_doclens_paddle18/merged.txt) | DocLens · PaddleOCR 1.8 | 56.64 | 61.02 | 52.12 | 64.66 | 56.19 | 66.41 | 50.32 | — | 59.58 | 61.30 | 已评 838/838 · 12-14 文档输入对照 |
<!-- results:other -->

### cn5 的 E2E 档案复评

从下列两个档案的逐题 `score` 计算旧 ACC。它们和第 4 节手录的 0 号（54.24）、2 号（49.96）分数不同，无法确认是同一次生成，单独列出。前两行分别与 Reasoner、Agent 的题集对齐。要比较只给标注页和输入整篇文档的差异，请看第一行和第三行。

| 档案 | 可答题数 | 旧 ACC | v1.1 Judge 均分 | 说明 |
| --- | ---: | ---: | ---: | --- |
| [Oracle E2E](../output/mmlongbench/qwen35_gold_pages/merged.json) | 838 | 54.36 | 62.55 | 仅标注页图像，无 OCR 和裁剪图 |
| [E2E](../output/mmlongbench/qwen35_a100_doc_prefix_mm4_rolling_seed0/merged.json) | 859 | 50.71 | 58.59 | 从 1082 题中排除 223 道不可答题，保留 4 道输入被截断的题 |
| E2E · 与 Oracle 同题 | 838 | 50.58 | 58.63 | 第二行的子集，复用相同的回答和判分 |

[复评脚本](../evaluations/direct_qa/run_e2e_baselines_v11.py) 读取旧抽取前的 `response`，按 v1.1 解析 `Answer:`，缺少前缀时保留全文。沿用原题、原标签和上表的 Qwen3.5-9B Judge。详见[分类型结果](../output/mmlongbench/judge_v11_qwen35_9b_e2e_cn5/summary.md)与[逐题分数](../output/mmlongbench/judge_v11_qwen35_9b_e2e_cn5/per_question.csv)。

### LoRA-962 的同题对照 · 2026-12-21

838 道同题上，LoRA-962 比全文 E2E 高 9.45 个百分点，比 Oracle E2E 高 5.53 个百分点。这两项比较均包含输入和回答协议差异。评估训练收益时，用相同证据页、OCR、裁剪图和 v5c 提示词的未训练 Reasoner 作基线。

| 对照（v1.1 Judge） | 题数 | 未训练 | LoRA-962 | Δ 均分 | 涨分 / 持平 / 降分 | 差值 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 标注页 Reasoner | 838 | 65.49 | 68.08 | +2.59 | 74 / 720 / 44 | [+0.21, +4.87] |
| 完整 Agent | 859 | 62.60 | 64.65 | +2.05 | 73 / 736 / 50 | [−0.33, +4.38] |

按原始题号配对，差值包含列表部分分。以 135 份文档为单位有放回重采样 20,000 次，每次对抽中文档内全部题的差值取平均，报告 2.5% 和 97.5% 分位数（NumPy default_rng，种子 20261221）。区间仅反映当前模型在文档之间的波动，未覆盖重新训练的种子差异。Agent 有 282 题的最终证据页列表发生变化。

标注页上，双方都正常作答的 747 题贡献了总净增分的 95.4%。Float 题提升最大（63.52 → 69.81），其中 6 题候选答案仅多了百分号便从 0 分变成 1 分。若仅将两边去掉百分号后文本相同的题按平分处理，838 题增益为 +1.87 个百分点。这是敏感性分析，主表保留原判分。

## 4. 飞书历史记录

保留原编号和原始精度。由于早期实验的评测范围与协议未全部核实，不计算它们相对 10 号的增益。原表 0 的 thinking 对照没有单独编号。5 号原表已划掉，保留备查，排除出有效对照。

| 编号 | 方法 | TXT | LAY | CHA | TAB | FIG | SIN | MUL | UNA | ACC | F1 | 分析 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Oracle E2E | 45.53 | 57.06 | 51.45 | 54.09 | 50.38 | 60.91 | 45.20 | — | 54.24 | — | — |
| — | 0 + thinking | 54.38 | 63.86 | 52.20 | 65.55 | 57.49 | 64.30 | 55.77 | — | 60.68 | — | — |
| 1 | 0 + OCR + crop | 55.57 | 61.71 | 55.52 | 65.22 | 55.24 | 67.57 | 51.62 | — | 60.79 | — | 原记录认为 OCR 和裁剪图带来提升，与 DocLens 结论一致 |
| 1.1 | 1 + thinking | 57.65 | 68.33 | 57.88 | 67.28 | 59.53 | 68.00 | 56.17 | — | 62.98 | — | — |
| 1.2 | 1.1 + 思考截断 | 58.50 | 69.91 | 58.45 | 68.22 | 62.10 | 68.83 | 58.89 | — | 64.61 | — | — |
| 2 | E2E | 47.25 | 48.31 | 49.23 | 50.54 | 43.87 | 56.99 | 40.75 | — | 49.96 | — | — |
| 3 | Memory | 43.07 | 44.76 | 40.90 | 43.32 | 35.35 | 52.85 | 29.65 | 3.14 | — | — | — |
| 4 | 3 + 状态栏 | 42.09 | 44.38 | 35.95 | 40.84 | 37.80 | 52.44 | 28.36 | — | — | — | — |
| ~~5~~ | ~~4 的 BM25 改为 ColEmbed~~ | 38.71 | 38.66 | 35.19 | 39.02 | 31.84 | 50.17 | 23.37 | — | 38.56 | — | **无效，实验代码有误** |
| 6 | 4 的检索器改为 ColEmbed | 42.64 | 42.68 | 36.52 | 43.08 | 36.48 | 53.19 | 27.34 | — | 42.00 | — | — |
| 7 | 6 + Reasoner v2 | 52.64 | 47.04 | 51.00 | 57.93 | 44.09 | 60.60 | 41.08 | — | 52.15 | 52.21 | 修改提示词并加入兜底评分 |
| 8 | 7 + 初始 RAG | 53.69 | 46.97 | 49.32 | 61.24 | 45.25 | 61.72 | 42.88 | — | 53.56 | 53.59 | 使用原问题检索 Top 10 |
| 9 | 8 + Locator 思考预算 | — | — | — | — | — | — | — | — | 55.43 | — | 限制 Locator 输出并重跑超限题目 |

7 号原始目录为 `/media/data4/leizh/longdoc/longdoc/output/agent/a100_1gpu_tp1_colembed_nvidia_reasoner_v2_raw_answerable_c24_mm3`。

## 5. 后续怎么补录

每个实验使用独立输出目录。训练跑完后先做评测，确认目录中有 `merged.txt` 和 `merged.json`。在仓库根目录运行[登记脚本](../evaluations/record_results.py)。以下示范用 10 号已有目录重录，保留原编号和备注。

```bash
cd /media/data5/leizh/longdoc/longdoc
run=output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3
python3 -B evaluations/record_results.py "$run" --group reasoner --name "Reasoner v5c + Extract v3"
```

- 换成新目录和实验名即可追加。GRPO 传实际含 `merged.txt` 的 `full/` 或 `lora/` 目录。`--group` 选择 `reasoner`、`agent` 或 `other`。备注用 `--note` 简述日期、对照组、唯一改动、训练种子或 checkpoint。
- 脚本按路径去重，核对题集、已评数和 ACC，更新对应结果行及 `results.tsv`。只处理以上两个固定可答题集。若出现异常，修复后用原目录重新登记。运行 `python3 -B evaluations/record_results.py --check` 可只读核验。
- 将 TSV 从第 2 行起复制到飞书表格的编号列。已有记录只需复制新增或变更的行。脚本不联网，基线对照、证据覆盖和文字结论在分析时单独更新。
