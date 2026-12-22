# DocScope 结构化标注与 Hybrid Reward v2

2026-12-18 · 训练数据已生成，奖励已接入 ms-swift。已用 cn7 返回的真实判分记录完成 Dev 回放，训练端从缓存复算的 2,936 个分数一致。尚未启动分布式训练。

## 交付文件

| 用途 | 文件 |
|---|---|
| 查看原始答案、类型、参考值、别名、备注和排除原因 | [review.csv](../../output/docscope_grpo_962/review.csv) |
| 全量结构化参考与来源 | [annotations.jsonl](../../output/docscope_grpo_962/annotations.jsonl) · [annotation_manifest.json](../../output/docscope_grpo_962/annotation_manifest.json) |
| 训练文件、同序审计文件和哈希 | [fixed.jsonl](../../output/docscope_grpo_962/bm25/fixed.jsonl) · [fixed.audit.jsonl](../../output/docscope_grpo_962/bm25/fixed.audit.jsonl) · [manifest.json](../../output/docscope_grpo_962/bm25/manifest.json) |
| 可复现标注 | [docscope_labels.py](../../training/docscope_grpo/docscope_labels.py) · [structured_answers.py](../../training/docscope_grpo/structured_answers.py) · [prepare_structured.py](../../training/docscope_grpo/prepare_structured.py) |
| 奖励与判分 | [hybrid_reward_v2.py](../../training/docscope_grpo/hybrid_reward_v2.py) · [structured_judge.py](../../training/docscope_grpo/structured_judge.py) · [ms-swift 插件](../../training/docscope_grpo/docscope_hybrid_v2_plugin.py) |
| 历史回放 | [统计](../../output/docscope_grpo_962/replay_offline/summary.json) · [LoRA 改分](../../output/docscope_grpo_962/replay_offline/lora_changes.jsonl) · [Full 改分](../../output/docscope_grpo_962/replay_offline/full_changes.jsonl) · [Dev 待判](../../output/docscope_grpo_962/replay_offline/dev_semantic_review.jsonl) |

## 标注口径

使用本地 `aaai_commit/DocScope/benchmark.json` 的 394 道 Dev 和 730 道 Test。记录原始文件和逐题预算表的 SHA-256。题目索引、物理页码和额外页码从 0 开始。按本地原始标签、题意和答案边界建立规则和逐题修订表，部分疑难题查看 facts 或对应页 OCR。没有调用远端模型做批量标注，也没有独立人工重审全部 PDF。原始数据保持不变。Test 已用于训练，后续评测需使用其他文档。

| 结构 | 全部 | 可训练 |
|---|---:|---:|
| 数值及可转换单位 | 740 | 619 |
| 实体、描述等单文本 | 158 | 144 |
| 不可答 | 78 | 70 |
| 无序集合 | 54 | 43 |
| 编号、代码等 | 47 | 42 |
| 对应关系或分项数值 | 18 | 17 |
| 日期、年份和时期 | 12 | 12 |
| 区间和界限 | 9 | 9 |
| 特殊单位写法 | 4 | 2 |
| 有序排名 | 3 | 3 |
| 布尔 | 1 | 1 |
| 合计 | 1,124 | 962 |

原 61 个可训练多项候选中，42 个是无序集合，12 个是分项，3 个有序，2 个是单文本，2 个只需单数值。另从其他类型补出 1 个集合和 5 个分项。第 200 题的 Shimmy, shudder 是同一行，第 1054 题的 Self-Test and Initialization 是同一服务。第 466 和 704 题的空集合是有效答案。

第 429 题第 31 页表格中 474,344 对应 South Vincom Retail LLC，修正原文 Sorth。第 459 题第 20、21 页贡献列为 0.2 与 0.5，采用 0.7 个百分点，旧答案 9.7 误用了增长率列。第 196 题加入原表所列的 28 psi。第 107、217、220 题根据事实补齐了学校、差值、服务类别。这些改动是本项目的训练标注，不能解释为官方勘误。第 941 题保留 4,337 并按汇率小数逗号解释为 4.337。

保持 v5c、长边 1,024、OCR、裁剪图、上限 8,192 token 和 12 张图，沿用问句 BM25 选同文档额外页。输入实际最高 8,180 token。892 条 T1、869 条 T2、70 条 U 共 1,831 组，重复第 1 行 T2 补齐后共 1,832 组。每个 step 四个不同问题，每题采样四次，共 458 步、7,328 次生成。旧 598 题的 1,183 条输入已逐条比对消息和图像路径。标签只进入 solution，策略不见 GT。U 沿用原始不可答标签，检查了空答案、页及事实关联，未穷尽所有可能的替代证据。奖励不衡量 missing 描述质量。

## 奖励定义

- 严格解析 v5c JSON，允许非空字符串和非空字符串数组。格式错误为 −0.1，可答题拒答或不可答题作答为 0，原始不可答题合法拒答为 1。分析和格式异常原文均不会送给 Judge。
- 数量、符号、币种、量级、百分数和百分点按参考口径检查。题目指定百分数可省略百分号，33%、0.33、33 个百分点有不同含义。编号、日期、区间和特殊单位使用标注别名。数值错误不交 Judge 翻案。
- 无序答案先匹配已知项和别名，支持明确可拆的单字符串。多余、重复项保留在分母。语义不清的残余项才交给 Judge 返回索引配对。程序先检查所有索引的类型和范围。配对冲突时只在 Judge 提出的候选边上取二分图最大匹配，每个预测项和参考项各用一次，再计算 2 × 匹配数 / (预测数 + 参考数)。标签有顺序或对象关系时要求全部正确。无自然顺序的第 3、164、401、1053 题需要对象名。规则严格，复杂自由表述仍可能漏判。
- 文本直接相等或明确别名直接给 1，其余复用 MMLongBench v1.1 单答案模板，用冻结 Qwen3.5-9B 判 0/1。标量格式异常时重试约束 JSON。多项匹配为本项目扩展。缓存绑定模型版本、问题、参考、预测和请求模板。更换权重时要调整 `DOCSCOPE_JUDGE_VERSION`。超时或判决非法会重试，仍失败就同步报错，当前步不更新。各 rank 的评分详情写入运行目录的 `rewards_v2.jsonl`。

## 离线回放

每次历史运行保留 1,184 个 G=4 的组，去掉 Swift 重复记录的最后一步。所有历史训练回答都能离线判分。

| 历史生成 | 回答数 | 改分 | 满分数变化 | 组内奖励有分差 |
|---|---:|---:|---:|---:|
| LoRA-598 | 4,736 | 172 | 3,418 → 3,577 | 359 → 337 |
| Full-598 | 4,736 | 124 | 3,546 → 3,667 | 296 → 287 |

新增满分的 159 和 121 个回答中，百分数题分别占 144 和 96。原来有分差的组中，分别有 23 和 11 组变成全对。相同轨迹下的奖励校正不能推断新训练后的表现。Dev 已有 8 次生成中，选取满足预算的 367 道题、2,936 个回答，138 个文本与 14 个列表待语义判分，按题目和最终回答去重后共 75 种。714 个回答违反严格格式，计 −0.1。没有把待判回答计为零分。

## cn7 真实判分与第 327 题的修复

[汇总](../../output/docscope_grpo_962/replay_online/summary.json) · [全部回答得分](../../output/docscope_grpo_962/replay_online/dev.jsonl) · [语义判分明细](../../output/docscope_grpo_962/replay_online/dev_semantic_review.jsonl)

152 个待判回答经残余列表合并后对应 73 个不同的请求。原运行缓存了 72 个成功结果。索引 327 的五条回答给出五个预测项，前三项直接命中，Judge 将 Insurance Management 与 Secretarial Management 都配给了同一项 Others。旧版连续三次收到相同的冲突配对后中断。

程序现在只计一次 Others，保留五个预测项，四个参考项，F1 为 8/9。已用原始返回完成恢复，汇总中 `dev.pending=0`。原失败记录保留供审计。未改变答案标注、训练输入、Judge 提示词或其他题型的分值。协议验证与语义准确性需要分别看待。

已有 Judge 缓存时，可在 cn5 的项目根目录执行以下命令重建结果。它仅在请求标识吻合、旧配对失败原文一致且所有索引合法时恢复冲突。遇到缺失或无效结果会报错，不能用来替代首次在线判分。

```bash
../.venv_grpo/bin/python -B -u -m training.docscope_grpo.replay_structured --cache-only --concurrency 24
```

## 执行顺序

在 cn5 运行。原脚本默认 `--max-num-seqs 8`，保留默认便于复现。以下显式设置为 24，保留每个调度批次 4,096 token 的预算。设置只对新进程生效，吞吐仍取决于显存和序列长度。若 28785 已转发到正确服务，可直接使用已有服务，避免重复启动。若要提高上限，先正常停止自己之前的服务，再启动新进程。

```bash
cd /media/data5/leizh/longdoc/longdoc
tmux new-session -s docscope_v2 'JUDGE_MAX_NUM_SEQS=24 bash training/docscope_grpo/start_cn7_judge.sh --extract auto'
```

按 Ctrl+B 再按 D 退出 tmux 界面。`--extract` 复用之前 16K 上下文的基座模型配置，别名 `p2-extract-v3`，通过 SSH 将 cn7 18785 转到 cn5 28785。训练和回放使用 Judge 提示词。若希望固定 GPU，将 auto 换成 cn7 的空闲卡号。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.docscope_grpo.replay_structured --online --concurrency 24
cat output/docscope_grpo_962/replay_online/summary.json
```

确认 pending 为 0，并检查 `replay_online/dev_semantic_review.jsonl` 中的文本误判与列表匹配。在训练时，每步只有 16 个回答，通常只有少量调用 Judge。回放并发与每题 rollout 数量相互独立。

四卡短测示例使用 cn5 的 0 至 3 号卡，可换成任意四张空闲 A6000。短测覆盖全部 11 种结构和最长、最多图的样本。保留旧的冻结 ViT 和 Aligner、仅更新 LLM、四卡 ZeRO-3 和 CPUAdam、colocate、学习率 1e-6、温度 0.8 和 beta=0。没有 `--hybrid-v2` 时仍按原 598 题启动。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_full_zero3.sh --hybrid-v2 --gpus 0 1 2 3
```

确认短测通过后，可用这次短测打印的 OUTPUT 目录校验全量配置。下面的变量需要填入实际短测路径。全量从原始基座开始，第 296 和 458 步各保存一个模型，写到 `/media/data4/leizh/docscope_grpo_962/`。训练日志、GPU 采样和汇总留在 `output/docscope_grpo_962/`。

```bash
cd /media/data5/leizh/longdoc/longdoc
read -r -p '粘贴本次短测的 OUTPUT 目录 ' smoke_dir
bash training/docscope_grpo/run_full_zero3.sh --hybrid-v2 --full-run --gpus 0 1 2 3 --after-smoke "$smoke_dir"
```

## 离线重建

现有文件可直接使用。仅在需要重建时，从项目根目录按以下顺序运行。使用既有页缓存、预算审计表、OCR 和本地分词器。

```bash
cd /media/data5/leizh/longdoc/longdoc
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=../.venv_grpo/bin/python
"$py" -B -m training.docscope_grpo.structured_answers &&
"$py" -B -m training.docscope_grpo.prepare_structured &&
"$py" -B -m training.docscope_grpo.replay_structured
```
