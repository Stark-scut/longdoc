# LongDoc 研究与工程交接

**更新于 2026-12-21，Asia/Shanghai。新会话先读第 1、2、6.5、9 节和 [MMProLong 专项计划](docs/MMProLong_REASONER_RL_PLAN.md)。** 相对路径均从 Git 根目录 `/media/data5/leizh/longdoc/longdoc` 解析，外层 `/media/data5/leizh/longdoc` 是工作区。`<任务>` 等是占位符。

## 1. 接手第一件事

用户要从 `/media/data4/leizh/datasets/MMProLong` 挑选适合 **Reasoner 语言主干 LoRA GRPO** 的训练数据。**2026-12-21 用户确认先审计，暂不决定首轮训练规模和 LoRA 初始化方式。** 新会话先按专项计划查公开版标注、污染风险、页图和预算，区分已核实的原始统计与待筛选的训练条数。第一轮只在对话中汇报审计，等用户确认再实现。本次交接只做了本地只读核查和文档整理，尚未构造 MMProLong 训练集或运行训练。

**上一轮 DocScope-962 已结束。** LoRA 和 Full-LLM 均完成 458 步，保留 296 和 458 的模型权重。已自动评测第 458 步，四项原协议与四项 v1.1 均为 `ok`，C8192 和 P0 也已补评。无需再次启动或恢复。完整 13 组 Reasoner 和 4 组 Agent 对照见 [docs/results.md](docs/results.md)。

| 模型 | Gold 原 ACC / F1 | Gold Judge | Agent 原 ACC / F1 | Agent Judge |
|---|---:|---:|---:|---:|
| 未训练 v5c / C8192 | 60.59 / 60.91 | 65.49 | 57.30 / 57.40 | 62.60 |
| Full-211 首次 / P0 | 64.90 / 65.02 | 70.56 | 60.82 / 60.89 | 66.61 |
| LoRA-962 | 62.72 / 62.80 | 68.08 | 58.85 / 59.10 | 64.65 |
| Full-LLM-962 | 54.10 / 54.13 | 63.26 | 52.96 / 52.99 | 62.96 |

数值为百分数。Gold 838 题，Agent 859 题。LoRA-962 相对未训练基线，Gold 原 ACC 与 Judge 分别提升 2.14、2.59 点，Agent 分别提升 1.55、2.05 点。Full-211 首次成绩最高，换种子后未复现。LoRA-962 是新阶段的主要参考，不据单轮实验推断算法普遍优劣。

**历史运行只读核查**。以[固定运行总表](output/docscope_grpo_962/pair_20261218_154754_872356/summary.md)和 [C8192 / P0 补评](output/agent/judge_v11_qwen35_9b_859/summary.md)为准。`latest_pair` 可能漂移。下列命令只读本地文件。

```bash
cd /media/data5/leizh/longdoc/longdoc
run=output/docscope_grpo_962/pair_20261218_154754_872356
lo="$run/lora/D2"
full="$run/full_$(basename "$run")"
realpath output/docscope_grpo_962/latest_pair
cat "$run/summary.md"
tail -n 8 "$run/launcher.log" "$run/lora.log" "$run/full.log"
tail -n 1 "$full/trainer/logging.jsonl"
ls -ld "$lo"/trainer/checkpoint-* "$full"/trainer/checkpoint-*
find "$run/eval" -type f \( -name official.json -o -name result.json -o -name pending.json \) -print
```

- 训练核查用 `$run/lora/plan.json`、`$full/plan.json` 和两侧实际 `trainer/args.json`，LoRA 的计划与固定数据在 `D2` 上一级。两侧训练目录都有 `train.log`、`resources.jsonl`、`quality.jsonl`、`rewards_v2.jsonl`、`trainer/{probe.jsonl,logging.jsonl,completions.jsonl}`，另有 LoRA `rollout.log`、Full `cpuadam.log` 和 `zero3_cpuadam.json`。最终耗时和训练质量查两组的 `summary.json`。
- LoRA adapter 在 `$lo/trainer/checkpoint-{296,458}`。评测用 CPU 合并一次的 `$run/eval/lora/model`。Full 的 `$full/trainer` 链到 `/media/data4/leizh/docscope_grpo_962/full_pair_20261218_154754_872356`，留意 data4 可用空间和软链。**仅保存这两步的模型，自动评测只取 458**。没有完整优化器续训状态。
- `$run/eval/<任务>/official.json` 记录 checkpoint、merged 哈希、原协议指标。任务名为 `lora_gold`、`lora_agent`、`full_gold`、`full_agent`。Gold 逐题文件在 `eval/lora_gold/lora/`、`eval/full_gold/full/`，Agent 在 `eval/{lora_agent,full_agent}/`，各查 `merged.json` 与 `merged.txt`。Gold 另查父目录 `comparison.json`，Agent 另查 `summary.json`、`evidence_coverage.md`、`samples/` 和 `snapshot/`。
- v1.1 结果在 `$run/eval/judge/<任务>/`，查 `plan.json`、`result.json`、`summary.csv`、`summary.md`、`per_question.csv`，异常时看 `pending.json`、列表计数告警、共享 `eval/judge/{cache,errors}` 及 `$run/judge_<任务>.log`。先核对完成数、来源哈希和 Judge 身份。
- 本轮操作手册见 [docscope_962_pair.md](docs/analysis/docscope_962_pair.md)。先前失败的 `pair_20261218_144552_766469` 在第 23 步前停止，不要与成功运行混用。日志比任何交接快照新。

## 2. 工作边界与沟通习惯

1. **所有模型和数据集下载、GPU 任务一律由用户本人执行。** Codex 负责本地查代码和日志、分析、按授权编写代码、提供命令。默认不执行 `nvidia-smi`、CUDA 探测、GPU 监控、训练、推理、在线 Judge/回放、服务预检、启动/停止服务、SSH 操作或下载。不要把过去单次短测授权延续到新会话。不要自动安装或升级环境。
2. 用户偏好中文，先结论、数值和建议，再讲原理。涉及实验选择时明确控制变量、代价和风险。用户说“先讨论”“等确认”时先停在方案阶段。仅要求分析时不改代码。历史任务的单次执行许可不自动延续。
3. 命令给可复制整段，写清节点、`cd`、解释器、卡号、并发、端口、输出目录和日志。后台进程给 PID、`tail -F` 或独立 tmux 窗口。脚本已后台化就不再套一层。用户曾把同一启动块粘贴两次。恢复前核对进程、锁、目录和完成标记，禁止宽泛 `pkill` 或按旧 PID 杀进程。共享机器空卡状态会变。
4. 仅在任务需要时做离线 CPU 检查，用 `CUDA_VISIBLE_DEVICES=''`、`HF_HUB_OFFLINE=1`、`python -B`。不自动提交、切分支、拉取、清理或覆盖既有工作。不要把密钥、密码写入文档或命令。
5. Git 分支 `feat/locator-evidence-memory`，交接时 HEAD `863ba13`。工作树已有大量未提交修改和未跟踪文件，含 `training/docscope_grpo/` 等核心工作。**只看 HEAD 无法恢复当前实现**。先 `git --no-optional-locks status --short`，严禁 `git clean`、`reset --hard` 或重新克隆替换现场。实验大文件、环境和跨盘 checkpoint 也不随 Git 迁移。
6. 重要结果希望同步到飞书。[docs/results.md](docs/results.md) 顶部有两张双协议对照表。[docs/results.tsv](docs/results.tsv) 仍为编号分项表的导出，不含新增的双协议表。未获授权不直接发送、编辑飞书。新增结果须保留来源、题集、评分协议、失败数量和实验参数，不能只记最高分。

## 3. 研究主线与代码地图

**目标**是把长文档中的“找哪些页、存哪些证据、何时求解”与“给定证据如何推理、何时拒答”分开。先用有标注证据的 DocScope 训练 Reasoner，测量迁移到 MMLongBench-Doc 的能力。再把 Reasoner 冻结，研究 Locator 的多轮 Agentic RL。基座为 Qwen3.5-9B。本次对照固定原 Locator，训练 Reasoner。工作区另有 [Locator GRPO](training/locator_grpo/README.md) 实现、短测目录和 `output/locator_grpo/docscope_512/`，本次未核实其完整训练结果。不要改动该并行工作的文件或服务。用户希望保留结构化接口，避免在训练链里为任意自由回答增加一个可学习的抽取器。

```text
DocScope 标注、整页图、OCR、crop → T1 / T2 / U → 固定顺序 → GRPO 训练 Reasoner
                                                     ↘ 类型规则 + 冻结 Judge
MMLongBench-Doc
  Gold    标注页 + OCR + crop ───────────────────────────┐
  Agent   问题 → 初搜 → Locator ↔ search / read_page / store │
                       ↖ 缺失反馈 ← Evidence Memory ────┴→ Reasoner
                                                     ├→ Extract v3 → 原始规则 ACC/F1
                                                     └→ 抽取前答案 → v1.1 Judge 均分
```

| 目录或文件 | 负责内容 |
|---|---|
| `agent/config.py`、`configs/agent/native.json`、`agent/{cli,launcher,client,scheduling}.py` | Agent 默认配置、运行入口、模型服务及请求调度。实验覆盖值看本次 `run_config.json` |
| `agent/{loop,tools,evidence,documents,retrieval}.py` | 控制器、工具权限和轮次、记忆去重、文档页索引、检索与选页 |
| `agent/prompts/{locator_v2,reasoner_v5c,extract_v3}.txt` | 三份在用提示词。保留早期版本用于复现 |
| `agent/{reasoner,reasoner_json_recovery,scoring,evaluation,evidence_coverage}.py`、`agent/metrics/mmlongbench.py` | Reasoner 请求、格式恢复、抽取、官方评分、汇总与证据覆盖 |
| `evaluations/agent/` | `encode_colembed_pages.py` 与 `serve_colembed.py` 建索引和检索服务，`start_cn7_colembed.sh` 跨节点，`run_locator_c_pair.py` 复现 C 对照 |
| `evaluations/direct_qa/` | `evidence_input.py`、`agent_reasoner_eval.py`、`run_gold_agent_reasoner.py` 做标注页评测，`reextract_gold_agent_reasoner.py` 重抽取，`run_grpo_gold_pair.py`、`run_grpo_598.py`、`run_grpo_962.py` 评测训练权重，`judge_mmlongbench_v11.py` 重评 |
| `training/reasoner_rl/` | 数据审计、DocScope 输入和 XL-DocBench 早期准备。旧计划和下载记录仅供追溯 |
| `training/docscope_grpo/`，下文简称 `T` | `prepare.py`、`train.py` 共用编码和训练配置，`docscope_pages.py`、`prepare_quantity.py`、`audit_quantity.py` 负责页资源、数值阶段与审计 |
| `T/docscope_labels.py`、`structured_answers.py`、`prepare_structured.py`、`structured_training.py` | 逐题修订、本地类型与参考答案、固定输入和训练预检 |
| `T/quantity_reward.py`、`hybrid_reward.py`、`hybrid_reward_v2.py`、`structured_judge.py`、`docscope_hybrid_v2_plugin.py` | 单位数值规则、公共 JSON 解析、v2 判分、Judge 缓存与并发、ms-swift 奖励插件。`replay_structured.py` 是对已有生成的回放 |
| `T/{lora_bench,lora_checks,lora_metrics,docscope_lora_probe}.py` | LoRA D2 训练、同步探针和资源/梯度校验 |
| `T/{full_zero3,docscope_zero3_probe,gpu_monitor}.py` | Full-LLM ZeRO-3、CPUAdam、阶段耗时和显卡资源。旧 `full_llm.py`、`full_fsdp2.json` 用于历史实验 |
| `T/run_962_pair.sh`、`T/pair_962.py` | 整套任务的启动、互斥、预检、训练验证、分组自动评测、Judge 队列和结果汇总 |
| `evaluations/direct_qa/run_agent_baselines_v11.py` | 已用 cn5 单卡复评 C8192、P0，按完整请求去重和复用判决。`output/agent/judge_v11_qwen35_9b_859/` 保存结果 |
| `docs/analysis/`、`evaluations/record_results.py`、`output/` | 分析报告、实验登记、日志与可追溯产物。按运行时的参数和原始数据复核旧报告 |

## 4. 推理算法与两套评测

### 4.1 Agent 当前采用 C8192

- 限定同一 PDF，在 ColEmbed 多向量检索中以 `S(q,p)=Σᵢ maxⱼ ⟨qᵢ,pⱼ⟩` 计算 MaxSim。控制器先用原问题取 top-10 和 OCR 片段。Locator v2 可继续搜索，也可直接按页号读。思考预算 4096，输出上限 8192，工具调用有格式纠正机会。
- `read_page` 每次至多 3 页，给 Locator 看整页图。`store` 仅能保存此前已读页，追加、去重、按版本记录。`call_reasoner(scope=all)` 以已存的全部页构造整页图、OCR 和裁剪图输入。证据不足会返回缺失信息供继续查找，同一版本避免重复请求。
- C 的后段控制保留早期搜索自由度。第 13 轮还没读页时强制读，第 14 轮记忆为空时要求存页，否则收紧到存页或求解。第 **15 轮内**由控制器对非空、有变化的记忆兜底调用 Reasoner。没有第 16 轮。Agent 上下文上限 65536，服务最多 128 张图片。即使页数少，crop 多也会触发图片上限。
- Gold 跳过 Locator，直接喂标注页。当前 Reasoner v5c 关闭额外 thinking，评测输出上限 8192。训练生成上限另为 1024。Locator、Extract v3 和外部 Judge 都不切到训练后的 Reasoner 权重。

### 4.2 输出协议与测量口径

每次只能输出一个 JSON 对象，顺序固定。数值也用字符串，多项答案保留元素边界。示例如下。

```json
{"analysis":"简短证据及推理","status":"answerable","answer":["A","B"]}
```

```json
{"analysis":"当前证据及关键缺口","status":"insufficient","missing":["缺少的具体事实"]}
```

1. **原始协议**。冻结基座运行 Extract v3，最多 2048 tokens，输入显式分成 `Question`、`Candidate_answer` 和 `Supporting_analysis`。解析成功优先用答案，列表用 JSON 数组。格式回退时传 `NONE` 和原文。随后运行本地规则。Int 使用 `int(float(pred))`，Float 有清洗、百分数和 1% 相对容差，Str 用精确匹配或 ANLS（归一化编辑相似度不超过 0.5 记零），List 长度不等直接零，等长后排序并精确比较或取各项 ANLS 最小值。
2. **原始 ACC** 是每题 score 的平均，包含部分分，报表全题分母含未答的零分。F1 按可答参考和非 `Not answerable` 预测数量计算精确率、召回率的调和平均。`scored`、满分数、ACC 是三个量。提取使用 LLM，最终分由规则算。
3. **v1.1 本地复评**。复用同一次推理的抽取前答案，格式回退用原文，未回答或空参考列表记零。参照 `../papers/MMLongBench/utils_prompt.py`，冻结 Qwen3.5-9B，温度 0、seed 42、上限 1024。单答案判 0/1，列表按覆盖数 `c` 计算 `min(1,2c/(预测项数+参考项数))`。报 Judge 均分，另查满分数与计数告警。保留本地原始题目和标签，不能声称采用了已修订的官方新版数据或复现了官方 Judge 模型。不要把 GT 类型交给模型再把结果并入旧表。
4. **题集**。Gold 固定 838 道可答题、135 份文档，单页 482、跨页 356。Agent 固定 859 道可答题，单页 487、跨页 372。覆盖分析排除 12 道空标注和 9 道越界标注。比较要同题集、同评分协议。两者直接相减不能单独归因于检索。按原始题号核对 `_sample_index` 和 `benchmark_sample_index`，禁止盲按行号对齐。Agent 的 `merged.json` 中 `evidence_pages` 是实际存页，GT 从 `snapshot/inputs/cases.json` 取。逐次调用内容另查轨迹。

## 5. DocScope 数据与 GRPO 实现

### 5.1 已完成的数据准备

- 原始 `../aaai_commit/DocScope/benchmark.json` 有 273 份文档、1,124 题，Dev 394、Test 730。**用户后来决定同时使用 Dev 和 Test，取消 OCR 对齐硬过滤，输入预算增加到 8192。** 本地 Test 已失去独立评测资格。`benchmark_ocr_aligned.json` 是旧对齐子集，不能替代本轮原始输入。`../DocScope` 是官方代码参考，其中 `code/eval/` 下的 `score_answer.py`、`score_pages.py`、`score_facts.py` 和 `score_bbox.py`与本项目 MMLongBench 协议分开。
- 依赖本地 `pdfs/`、`stage2_blocks_cache.jsonl`、`visual_crops/`、`crop_captions.jsonl`。历史 Dev 8 次采样见 `output/docscope_dev/qwen35_9b_v5c_n8/generations.jsonl`，`judge_qwen35_9b_docscope/` 是旧 DocScope 评分。按 8 次命中率选难度的早期方案没有用来替代本轮固定顺序。
- `output/analysis/docscope_answer_types/all_formats_8192.csv` 是历史预算审计表。`output/docscope_grpo_598/page_inventory.json`、页面资源及 `bm25/` 被 962 复用。不要按实验名清理旧缓存。
- 本轮数据根目录 `output/docscope_grpo_962/` 下有 [review.csv](output/docscope_grpo_962/review.csv)、`annotations.jsonl`、`annotation_manifest.json`、[bm25/manifest.json](output/docscope_grpo_962/bm25/manifest.json)、`bm25/fixed.jsonl` 和同序 `fixed.audit.jsonl`。独立问题数 962，涉及 269 份文档，Dev 367、Test 595。结构化参考由**本地规则和逐题修订**产生，保留原始记录。未用 cn7 批量生成全部标签，也未逐 PDF 完成人工复核。类型是本项目的训练标注。细节见 [Hybrid v2 报告](docs/analysis/docscope_hybrid_v2_20261218.md)，其中“尚未启动”的时间状态已更新。

| 本地答案类型 | 原始 1,124 | 纳入 962 |
|---|---:|---:|
| 数值、金额、可换算单位 | 740 | 619 |
| 单文本 | 158 | 144 |
| 不可答 | 78 | 70 |
| 无序集合 | 54 | 43 |
| 标识符 | 47 | 42 |
| 分项或对应关系 | 18 | 17 |
| 日期与时期 | 12 | 12 |
| 区间 | 9 | 9 |
| 特殊单位写法 | 4 | 2 |
| 有序排名 | 3 | 3 |
| 布尔 | 1 | 1 |

早期粗分的数值候选与当前结构化口径不同。核对排除项按 `review.csv` 的逐题原因，不要把所有差额都归到超长。

**构造方式**

1. T1 为 892 条可答题的完整标注页。T2 为其中 869 题加一页同文档、非标注且符合预算的 BM25 候选页。候选可能含替代证据，不保证完全无关。U 为 70 道原标注不可答题，区别于故意删证据的可答题。DocScope 这轮干扰页没有使用 ColEmbed。
2. 查询用问题，页文本来自 OCR 和图注。`agent/documents.py` 中 BM25 为 `Σₜ log(1+(N−dfₜ+0.5)/(dfₜ+0.5)) · 2.5 fₜ / (fₜ+1.5(0.25+0.75 |p|/平均页长))`。物理页索引从 0 起，OCR 的 `page_num` 转换时减 1，按页序组装图文，区别于印刷页码。GT 只进入 `solution`，不得放入策略可见输入。
3. 整页长边 1024，含 OCR 和 crop，共至多 12 张图。按模板文本 token 加每图 `H′W′/1024−1` 估算图片占位符展开增量，`H′,W′` 取 32 对齐的 resize 结果。实测训练集最大输入 8180。旧 598 的 1183 条非补齐输入已核对消息和图片路径。
4. 1831 条输入重复第 1 行 T2 补到 **1832 组**，每步 4 个不同问题、每题 4 个回答，共 **458 步、7328 次生成/模型**。顺序种子 20261215。两侧清单可用 `source_line` 关联原审计记录。固定数据 SHA-256 为 `6d6eae859b088f8d0d96d44b2f99b25a8d8fa0d32bb41f615710acec379fcb1e`。

### 5.2 Hybrid Reward v2 已接入训练

调用路径为 `docscope_hybrid_v2_plugin.py → structured_judge.py → hybrid_reward_v2.py`。规则先处理能确定的样本，只有未决语义交给冻结模型。奖励不经过 Extract v3。

| 情形 | 奖励与边界 |
|---|---|
| 输出 JSON 不合约 | −0.1。检查键顺序、非空分析、合法状态和字符串或非空字符串数组，兼容解析器允许的空 think 前缀 |
| 可答题拒答、不可答题作答 | 0 |
| U 合规拒答 | 1。尚未评估 `missing` 的事实质量 |
| 标量 | 支持单元素数组归一。按币种、单位、量级、符号、百分数与百分点等匹配，数值错误不让 Judge 覆盖。标识符、日期、区间等用规则和别名 |
| 文字 | 明确匹配给 1，未决时用 v1.1 单答案提示判 0/1。仅传所需问题、参考和候选，分析不送审 |
| 无序集合 | 先消去精确匹配及别名，剩余项请求候选配对。校验下标后仅在合法边上做二分图最大匹配。得分 `2(已匹配项数+剩余最大匹配数)/(原预测项数+参考项数)`，多报和重复受罚。空集合按实现单独处理 |
| 有序、分项 | 排名顺序或对象与值的对应关系必须满足标注要求 |

- `output/docscope_grpo_962/judge-v2/` 为训练判分缓存，和评测缓存隔离。键绑定模型版本、请求模板、题目、参考与候选，使用锁、并发去重和原子落盘。换权重要更新 `DOCSCOPE_JUDGE_VERSION`。超时或非法输出重试，仍失败时各 rank 协调报错，在参数更新前停止，不能静默记零。
- 回放用于校验旧生成重新计奖和缓存一致性。`replay_online/summary.json` 对应 2936 条 Dev 回放记录，缓存复算一致。历史重复配对问题促成最大匹配。首轮 962 的第 542 号样本消去精确项后仅剩 1 对，Judge 仍返回 `reference=1` 越界，两组各完成 22 步后停止，无 checkpoint。已约束合法索引、隔离新旧缓存并把该请求纳入在线预检。原失败目录无法用评测恢复续训。

### 5.3 GRPO 的计算与“有效训练量”

当前直接从基座做 GRPO，没有先做独立格式 SFT。ms-swift 实现可对照 `../.venv_grpo_ds0199/lib/python3.12/site-packages/swift/rl_core/advantage.py` 和 `swift/rlhf_trainers/grpo_trainer.py` 的 `_prepare_batch_inputs` 与 loss。按同一输入的 $G=4$ 个奖励做组内均值和样本标准差归一。

$$
\bar r=\frac1G\sum_{i=1}^G r_i,\qquad
s=\sqrt{\frac{\sum_i(r_i-\bar r)^2}{G-1}},\qquad
A_i=\frac{r_i-\bar r}{s+10^{-4}}.
$$

当前 `loss_type=grpo`，按 token 取重要性比率 $\rho_{it}=\exp(\log\pi_\theta(y_{it})-\log\pi_{\rm old}(y_{it}))$，省略相同的提示和已生成前缀条件。$m_{it}$ 是有效回答 token 掩码，$B$ 为批内回答数。当前配置的目标主体为

$$
\mathcal L=-\frac{1}{B}\sum_i
\frac{\sum_t m_{it}\min(\rho_{it}A_i,\operatorname{clip}(\rho_{it},0.8,1.2)A_i)}
{\max(1,\sum_t m_{it})}.
$$

`beta=0` 省去参考模型 KL，当前路径仍计算无梯度的旧策略 log probability。`num_iterations=1`、同步采样。全组同奖时优势全零。`mixed_groups` 是组内奖励有差异的输入组数，可能来自部分分或格式罚分。它与独立问题数、出现非零梯度的优化步数、权重发生变化的步数分别统计。loss 接近零也可能有梯度。检查 `grad_norm`、混合组、截断率、奖励分布及跨 rank 探针，不能仅凭 loss 或 reward 单调性判断训练正常。

### 5.4 当前 962 成对训练的实际设置

| 参数 | LoRA-LLM D2 | Full-LLM |
|---|---|---|
| cn5 卡号 | 0、1 更新，2 独立 rollout | 3、4、5、6 更新，各 rank 同卡 rollout |
| 更新范围 | 语言主干 all-linear，r=16、alpha=32、dropout=0，43,278,336 参数 | 全部语言参数 8,953,803,264。视觉编码器及对齐共 456,010,480 冻结 |
| 训练后端 | DeepSpeed ZeRO-2，冻结 ViT 和 Aligner，无阶段性模型或优化器 offload | DeepSpeed ZeRO-3，仅优化器用 CPUAdam offload，参数不做常驻 CPU offload |
| rollout | server，TP1、DP1、16 seq、显存比例 0.80、sleep 0，`vllm_enable_lora=false` | colocate，TP1、每卡 4 seq、显存比例 0.53、sleep 2、`move_model_batches=8` |
| 学习率 | 1e-5 | 1e-6 |
| 全局回答数 | 2 × micro 1 × 累积 8 = 16 | 4 × micro 1 × 累积 4 = 16 |
| 评测 GPU | Gold 0，Agent 1 基座与 2 Reasoner | Gold 3、4，Agent 5 基座与 6 Reasoner |

- 共用 Qwen3.5-9B、BF16、`flash_attn`、非重入梯度检查点，常数学习率，weight decay 0.1、最大梯度范数 1，训练和 data seed 42。生成批量 16，`steps_per_generation` 对应 8/4。温度 0.8、top-p 1、top-k 0。关闭 shuffle、动态换题与异步生成。
- 输入上限 8192，回答 1024，`max_length=9216`，`truncation_strategy=delete`，vLLM 上下文 10240，图像像素范围 4096 至 1048576。eager 开，prefix cache 关，MM processor cache 0。vLLM 没有开启 LoRA 增量同步，不能用 adapter 大小直接估计同步成本。Full 的 DeepSpeed CPUAdam 和 Swift 的 `offload_model/offload_optimizer` 是两套开关。
- 7 号 A6000 掉线后，已将 LoRA 推理副本缩到 GPU 2 一张，保留两卡参数更新和四卡 Full。各组训练校验成功即各自启动 Gold 与 Agent。Gold 每卡并发 48，生成后切回基座抽取。Agent 并发 24。等两个训练都结束后才按任务串行跑 v1.1，每任务并发 24，避免与训练奖励争用同一服务。

## 6. 实验台账与可以支持的判断

所有分数用百分数，差值用百分点。下文 `M` 表示 `output/mmlongbench`，`A` 表示 `output/agent`。历史编号、来源分项和早期飞书手录结果见 [results.md](docs/results.md)。训练配置优先查每轮 `plan.json`、`args.json`，评测权重以 `run_config.json` 的模型路径为准。

### 6.1 无训练提示词与抽取实验

以下是 Gold 原协议 ACC。每个后缀接在 `M/qwen35_gold_ocr_crops` 后，查对应目录 `merged.txt`、`merged.json`。重抽取复用已有生成，不能视作独立模型训练。

| 后缀或实验 | ACC | 说明 |
|---|---:|---|
| 无后缀，e2e | 60.79 | 历史直接问答对照，837/838 道完成，1 道异常按零计 |
| `_agent_reasoner_v2` → `_agent_reasoner_v2_reextract_v2` | 56.32 → 55.29 | 修改抽取协议未带来提升 |
| `_agent_reasoner_v3` → 同名前缀追加 `_reextract_v2` / `_reextract_v3` | 58.20 → 58.26 / 58.96 | v3 Reasoner 改善，Extract v2 变化小 |
| `_agent_reasoner_v4{a,b,c}_extract_v3` | 59.53 / 57.32 / 58.76 | v4a 最高 |
| `_agent_reasoner_v5{a,b,c}_extract_v3` | 58.78 / 58.58 / **60.59** | 选定 v5c + Extract v3 为未训练对照 |

另有 DocLens 输入对照 `M/qwen35_gold_doclens_paddle15` 和 `M/qwen35_gold_doclens_paddle18`，同批 838 题的原协议 ACC 分别为 59.85 和 59.58，F1 为 61.54 和 61.30。该对照没有支持直接更换 OCR 就能提高总分的判断。

[Gold 基线原表](output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3/merged.txt) 与 [早期提示及协议分析](docs/analysis/reasoner_vs_e2e_for_gemini.md)。用户已决定把主要精力移到训练、数据与迁移，不再无限试 prompt。MMLongBench 已反复用于选方案，结果有选择偏差风险。

### 6.2 已完成的 Gold 对照

历史权重结果按 `M/docscope_grpo_<标识>_v5c_extract_v3/<模式>/merged.txt` 定位，逐题换成 `merged.json`。如 `211`、`full` 对应 [Full-211 原表](output/mmlongbench/docscope_grpo_211_v5c_extract_v3/full/merged.txt)。v1.1 历史值来自 [11 组同题重评](output/mmlongbench/judge_v11_qwen35_9b_838/full/summary.csv)，另见 [评分协议报告](docs/analysis/mmlongbench_v11_judge_B_20261218.md)。**只在同列比较训练收益。**

| 记录 | 实验 | 标识 / 模式 | 原 ACC | 原 F1 | Judge 均分 |
|---|---|---|---:|---:|---:|
| 10 | 未训练 v5c | 上节基线 | 60.59 | 60.91 | 65.490 |
| 11 | LoRA-211 | `211/lora` | 61.76 | 61.87 | 67.304 |
| 12 | Full-211 seed 42 | `211/full` | **64.90** | 65.02 | **70.559** |
| 28 | Full-211-R2 seed 2026 | `full211_r2_seed2026/full` | 59.61 | 60.33 | 66.096 |
| 13 | Hybrid LoRA-94 | `hybrid_lora94/lora` | 59.73 | 59.80 | 64.154 |
| 14 | Hybrid Full-94 | `hybrid_full94/full` | 56.19 | 56.19 | 66.671 |
| 15 | P2 仅 LLM | `p2_full_llm211/full` | 62.02 | 62.62 | 68.206 |
| 16 | P3 LLM + Aligner | `p3_llm_aligner211/full` | 61.39 | 61.46 | 67.615 |
| 17 | P4 全模块，仅 T1 | `p4_full_t1_211/full` | 57.20 | 57.27 | 62.693 |
| 29 | LoRA-598 | `598_lora296/lora` | 59.42 | 59.45 | 67.185 |
| 30 | Full-LLM-598 | `598_full296/full` | 58.88 | 58.91 | 67.764 |
| 对照表 | LoRA-962 | [lora_gold](output/docscope_grpo_962/pair_20261218_154754_872356/eval/lora_gold/official.json) | 62.724 | 62.799 | 68.079 |
| 对照表 | Full-LLM-962 | [full_gold](output/docscope_grpo_962/pair_20261218_154754_872356/eval/full_gold/official.json) | 54.098 | 54.130 | 63.263 |

**各轮做过什么，哪些结论有限**

- **211 系列**。`output/docscope_grpo_pilot/`，早期配对见 `comparisons/pair_20261215_114224_2432637`。111 个独立数值问题各有 1 条完整证据输入，100 个另有同题加一页的输入。每步 1 题 × 4 个回答，211 步、844 次生成，规则奖励。早期 Full 更新 LLM、ViT、Aligner 三者。P2、P3 保持这份输入，调整更新模块。P4 保留题序，把 100 个加页位置换成重复 T1，111 题中 100 题各见两次。P4 下降与加页有帮助的假说一致，输入长度和训练随机性仍需排除。[P3/P4 对照](docs/analysis/docscope_grpo_p3_p4_20261217.md)
- **复现风险**。Full-211-R2 保持数据种子 42 和同一输入，训练种子由 42 改为 2026。ACC 低 5.29 点，跨页 57.62 → 50.81。两次 ACC 均值 62.25。不能拿第一次最高值证明全模块更新更好，也没有足够重复证明 LoRA 更稳定。[R2 对照](docs/analysis/docscope_grpo_full211_r2_20261217.md)
- **Hybrid-94**。`output/docscope_grpo_hybrid/`。264 道独立题含 15 道不可答，另重复 112 次，4 题 × 4 个回答、94 步。规则 + Judge 初版同时改了数据、奖励与每步题数。Full-94 的 640 道已作答标量题里，639 道原始答案是数组，629 道是单元素数组。事后归一化诊断可到 61.69，不能替换官方 56.19。协议错配确实存在，不能单独归罪于混合奖励。[四轮对照](docs/analysis/docscope_grpo_four_runs_20261216.md)
- **598**。扩展金额、币种、单位和量级，598 T1 + 585 T2 + 1 补齐，4 × 4、296 步，双方冻结视觉和对齐，仅数值规则。LoRA / Full 在 1184 组中分别有 359 / 296 组奖励不全相同，涉及 262 / 239 个独立题，非零梯度步 215 / 205。448 道数值题 ACC 60.27 → 62.05 / 62.50，149 道列表题 46.85 → 34.84 / 30.72。多个值合并进一个字符串明显增多，原规则对列表长度敏感。两组 Judge 均分却都超过基线。扩展类型、加入结构奖励和保留双评分由此而来。[逐题分析](docs/analysis/docscope_grpo_598_20261218.md)
- 598 有效目录为 `output/docscope_grpo_598/lora_zero2_20261218_000918_3452218` 与 `output/docscope_grpo_598/full_llm_zero3_296_20261218_004501_3535569`，勿使用重复启动的 `004637_3539697`。`analysis_296/` 有 `train.txt`、`train_groups.csv`、`reward_curves.{csv,html,png}`、`paired.csv`、`list_audit.csv` 等。两组 Agent 因检索连接失败未得有效成绩，查 [eval_296/summary.json](output/docscope_grpo_598/eval_296/summary.json)。不要用 Gold 填 Agent。

### 6.3 已完成的 Agent 对照

表中分数为 **859 题**原协议百分数。后五列为 **838 题**有效标注的覆盖题数，最后一列是“带全请求过且最终 score=1”的交集。每行输出目录中可查 `merged.txt`、`evidence_coverage.md`。首列目录相对 `A`，最后两行使用独立链接。

| 实验与目录 | ACC | F1 | 搜全 | 读全 | 存全 | 带全请求 | 带全且满分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 接 v5c · `cn5_col3_agent4_locator_v2_reasoner_v5c_extract_v3_c24` | 56.13 | 56.19 | 722 | 651 | 598 | 598 | 372 |
| A · `cn5_locator_ab_v5c_c24/A` | 56.31 | 56.38 | 720 | 652 | 628 | 628 | 371 |
| B · `cn5_locator_ab_v5c_c24/B` | 55.93 | 56.00 | 720 | 674 | 645 | 645 | 379 |
| C3072 · `cn5_locator_c_v5c_8192_vs_3072_c24/C3072` | 56.68 | 56.88 | 721 | 646 | 620 | 620 | 375 |
| C8192 · `cn5_locator_c_v5c_8192_vs_3072_c24/C8192` | 57.30 | 57.40 | 719 | 649 | 627 | 627 | 377 |
| P0 · `p0_c8192_full211_cn7_c24` | **60.82** | 60.89 | 717 | 644 | 622 | 622 | 402 |
| [LoRA-962 证据覆盖](output/docscope_grpo_962/pair_20261218_154754_872356/eval/lora_agent/evidence_coverage.md) | 58.855 | 59.096 | 722 | 640 | 618 | 618 | 384 |
| [Full-LLM-962 证据覆盖](output/docscope_grpo_962/pair_20261218_154754_872356/eval/full_agent/evidence_coverage.md) | 52.959 | 52.990 | 718 | 658 | 638 | 638 | 316 |

A 从首轮提醒预留存页和作答轮次。B 在 A 上用 Locator v3 加未读候选提示，存全更多，整体 ACC 未升。C 从第 13 轮才开始收尾，比较 Reasoner 的 3072 和 8192 输出上限，保留后者为系统基线。P0 将 Reasoner 换成第一次 Full-211。各行读全按实际读页并集统计，直接按页号读会绕开搜索，因此不能按漏斗简单相除。标注页齐全也不保证图片清楚、无干扰或模型答对。参见 [A/B](docs/analysis/agent_locator_ab_v5c_20261214.md) 和 [C](output/agent/locator_c_v5c_analysis/report.md)。

### 6.4 本轮 LoRA 已确认的观察

- **训练**。12-18 15:49 至 12-19 03:40，含启动约 42,666.92 秒，即 11 小时 51 分，三卡约 35.56 GPU·h。458 步权重有变化，361 步非零梯度，594/1832 组有不同奖励（32.42%）。平均 reward 0.7231，严格满奖率 71.66%，格式有效 98.06%，Judge 路由约 6.02%，截断约 0.68%，平均约 168 个回答 token。梯度探针最大采样相对误差约 0.00464，观察到另一 rank 信号。见 [D2 汇总](output/docscope_grpo_962/pair_20261218_154754_872356/lora/D2/summary.json)。这项抽样验证只支持本次运行。
- **Gold**。较未训练基线 +2.14 点，775 题计分，63 道 insufficient，最终错误 0。满分 472 → 486，逐题升 59、降 42。单页 67.90 → 69.37，跨页 50.69 → 53.72。Int / Float / Str / List 从 53.63 / 72.33 / 69.67 / 46.85 变为 55.36 / 75.47 / 70.31 / 51.14。LoRA-598 的 List 为 34.84。相较 598 有明显恢复，但样本、步骤和奖励都变了，无法仅凭这一轮确定原因。
- **Agent**。较 C8192 +1.55 点，满分 455 → 467，逐题升 60、降 46。Int / Float / Str / List 从 51.51 / 68.55 / 67.11 / 40.70 变为 49.16 / 72.33 / 69.20 / 46.73。带全请求少 9 题，带全且满分多 7 题，题目集合并不完全相同。
- [Agent 明细](output/docscope_grpo_962/pair_20261218_154754_872356/eval/lora_agent/summary.json) 中 811 道正常作答，15 道协议异常原文回退均获得评分，其中 2 道满分。合计 826 道计分。其余 31 道达到轮次上限、1 道上下文上限、1 道 HTTP 400（第 108 号样本超过 128 张图）。`errors=16` 包含回退样本，`scoring_errors=0`。`run_finished=true`、`evaluation_complete=false` 与编排状态 `ok` 可同时成立。第 15 轮控制器兜底 67 次、20 道满分。

### 6.5 962 的关键教训与迁移约束

**训练与效果**。两模型都生成 7328 个回答。LoRA 三卡约 11 小时 51 分，Full 四卡约 21 小时 05 分，合计各约 35.56 和 84.30 GPU·h，均不含独占远端 Judge 的成本。Full 平均训练 reward 更高（0.7476 对 0.7231），但在两套下游协议下均低于 LoRA。Full 的 760 个张量校验通过，457 对相邻步骤的同步探针发生变化。[Full 训练汇总](output/docscope_grpo_962/pair_20261218_154754_872356/full_pair_20261218_154754_872356/summary.json) 可用于复核。

| 指标 | LoRA-962 | Full-LLM-962 |
|---|---:|---:|
| 非零优势组 / 1832 | 594（32.42%） | 475（25.93%） |
| 有非零优势的独立问题 / 962 | 437 | 388 |
| 非零梯度步 / 458 | 361 | 322 |
| Gold 中已计分的单值题 | 644 | 615 |
| 其中原始回答为单元素数组 | 6 | 605 |
| 抽取后仍为单元素数组 | 5 | 112 |
| Gold 拒答 | 63 | 93 |
| Agent 达到轮次上限 | 31 | 55 |
| 其中最终已存全标注页 | 14 | 35 |

**格式退化从训练早期出现。** 查两侧 `trainer/completions.jsonl`，按 step 去重（最后一步重复落盘），仅统计格式合法且已回答的标量训练题。Full 在第 1–25、26–50、51–75、297–458 步的单元素数组比例依次为 1.73%、78.19%、98.87%、99.29%。LoRA 对应为 2.91%、1.43%、2.04%、0.18%。`hybrid_reward_v2.score` 在评分前把长度为 1 的数组自动展开，内容相同的 `"3"` 与 `["3"]` 可得同分。这一机制允许类型退化，尚无单因素实验能确定其全部成因。新奖励应先记录原始类型，另算内容分和结构分。

**离线诊断**。只对参考为 Int、Float、Str 的题，将抽取结果中的单元素数组展开后按旧规则重算，Full Gold 从 54.10 到 59.61，Full Agent 从 52.96 到 58.64。此诊断使用 GT 类型，禁止替换正式分或把 GT 类型传给评测模型。两模型都作答的 736 道 Gold 题上，Judge 均分为 LoRA 74.84、Full 71.47。格式以外还应跟踪内容正确率和拒答。按文档配对 bootstrap 的不确定性不包含训练随机性。

**补评**。C8192、P0 的 1718 条记录合成 1192 个不同请求，复用 719 条缓存，新增 473 条判决。两组共享一道列表计数告警。Full-962 Agent 另有一道告警。核查 `list_count_warnings.csv`，保留原协议和 v1.1 的原始口径。

## 7. 工程决策、效率与未解决问题

### 已变更并采用

- 早期 Full 使用 FSDP2 CPU Offload。Hybrid-94 首次 Full 在 91/94 附近遇到 NCCL watchdog，另一次跑完。旧 Full 重跑四次中途保存相关窗口合计约 4205 秒，约占墙钟 29%。这促成减少保存次数、把大权重放到 data4。当前 962 仍特意保留第 296 步用于后续诊断，不能从旧的“只存最后”覆盖这一决定。
- 旧双卡 LoRA 曾出现只有后半批有信号的 23 步主进程均记录零梯度，后续 DDP 探针有跨 rank 不一致。它值得警惕，无法单靠这一现象解释所有效果下降。用户已放弃 D1，沿用经探针检查的 DeepSpeed ZeRO-2 D2，Full 走 ZeRO-3 CPUAdam。分布式同步交给框架和 DeepSpeed，项目代码负责监测、验证和失败保护。早期 F0/F1/F2/L1/L2 是审查阶段实验设计，未按整套跑完。见 [历史系统审查](docs/analysis/reasoner_grpo_system_audit_20261216.md)。
- 资源记录已经纳入新脚本。早期缺少资源流的实验不能追溯出真实 GPU 利用率。训练总耗时算启动、保存和退出，稳态单步另报。统计 GPU·h 时明确是否计入远端 Judge。单卡服务的并发上限、客户端并发和同一时刻实际运行请求数是不同指标。

### 本轮已观察和仍需验证的性能问题

以下为两组最终 `summary.json` 的第 3–458 步稳态统计。平均每步以稳态秒数除以 456。推理、权重同步及训练前反向为 rank 0 主机计时，单位秒。同步包含在推理中，各项有嵌套或异步等待，不能直接相加。

| 运行 | 平均每步 | 其中推理 | 推理内权重同步 | 训练 loss 前向与反向 |
|---|---:|---:|---:|---:|
| LoRA-962 | 91.52 | 35.69 | 3.11 | 38.81 |
| Full-962 | 163.23 | 60.81 | 12.90 | 67.50 |

- LoRA 稳态约 0.175 回答/秒、29.38 输出 token/秒、4.77 GPU·h/千回答。GPU 0、1、2 成功采样平均利用率约 59.55%、87.08%、27.89%，峰值 31419、29861、41541 MiB，各 3531 个采样点，另有 22 次采样异常。同步生成时训练卡和推理卡交替等待。尚无相同负载下证明独立 rollout 必然更快的结论。
- Full-598 约 8 小时 45 分。Full-962 比 598 的 296 步多约 55%，稳态单步相对历史 105.29 秒慢约 55%。Full-962 四卡成功采样的平均利用率约 60.0%，有 46 次采样异常，稳态 14.62 输出 token/秒，11.34 GPU·h/千回答。第 296 步附近保存间隔约 192 秒。第 392 步有一张卡推理约 110 秒，另几张约 59 秒，后者在 reward 路径等待约 50 秒，当步无 Judge 请求。不能把整段等待都归给远端 Judge。
- **原因待证**。可能有慢 rank、CPU/PCIe、ZeRO 参数聚合和权重搬运、机器负载或驱动状态影响。7 号卡掉线仅为同期现象。资源采样间隔中位数也从约 5.16 秒增至 11.83 秒。不要把主机计时简单相加、用一次 GPU 利用率代替吞吐，或把 `NCCL_NET=Socket` 解读为所有单机通信必经 CPU 网络。进一步的硬件检查由用户执行。

## 8. 环境、数据路径与常用命令

| 用途 | 路径或版本 |
|---|---|
| cn5 | RTX A6000 48 GB，历史 8 张，本轮按 0–6 共 7 张配置。实际可用性请用户确认 |
| 编排、评测 | `../.venv_grpo/bin/python`，不依赖 DeepSpeed |
| 训练 | `../.venv_grpo_ds0199/bin/python`，独立环境 DeepSpeed 0.19.9。不要用默认 shell 的 Python 替换 |
| 主要版本 | Python 3.12.16，ms-swift 4.5.0，PyTorch 2.11.0+cu129，vLLM 0.24.0+cu129，Transformers 5.12.1，Accelerate 1.15，PEFT 0.19，TRL 0.29.1 |
| 加速依赖 | flash-attn 2.8.3，flash-linear-attention 0.5.2，causal-conv1d 1.6.2.post1，xgrammar 0.2.3，NCCL 2.28.9。安装版本不等于每层都已命中对应 kernel |
| 启动环境 | 训练封装默认 `CUDA_HOME=/usr/local/cuda-12.4`，与 wheel 自带 CUDA 分开看。保留现有 `NCCL_IB_DISABLE=1`、`NCCL_NET=Socket`、本机代理例外与离线设置 |
| 基座与检索器 | `/media/data5/leizh/models/Qwen3.5-9B`、`/media/data5/leizh/models/nemotron-colembed-vl-4b-v2` |
| 检索索引 | `output/agent/indexes/nemotron_colembed_vl_4b_v2/manifest.json`，MMLongBench 索引 ID 前缀 `9356451612e9`。不要拿这套索引检索 DocScope |
| MMLongBench 数据 | `../aaai_commit/data/mmlongbench/` 下 `documents/`、`samples.json`、`images_1024/`、`stage2_blocks_cache.jsonl`、`visual_crops/`、`crop_captions.jsonl` 和独立 `paddleocr18/` |
| OCR 历史 | `../paddleocr/{test_paddleocr18,batch_paddleocr18,paddleocr18_vllm}.py`，原生环境 `/media/data4/leizh/anaconda3/envs/paddleocr_vl18/bin/python`。`imgs/page_0001_…` 页号从 1 起。既有实验的 OCR 来源查输入清单，不默认替换成 PaddleOCR 1.8 |
| MMProLong 新阶段 | `/media/data4/leizh/datasets/MMProLong/` 为导出数据，旁边 `MMProLong-Data-Public/README.md` 是数据卡。公开语料由作者另行构造，未完成基准去污染。详见[专项计划](docs/MMProLong_REASONER_RL_PLAN.md) |
| 后续候选数据 | `../aaai_commit/data/XL-DocBench/{original/code,documents,reports}`。2026-12-15 的 `reports/download_summary.json` 记录 292 份尝试、202 份成功、53790 页已验证，完整上下文单文档 841、跨文档 63。尚未用于 962，不应假定全集可用 |
| 参考论文 | `../papers/`。QwenLong-L1 提供混合奖励思路，Read Before You Use 的短/中长度课程未采用，XL-DocBench 可参考规则。当前实现和判分以本地代码为准 |

### 8.1 新会话可做的本地只读核验

以下命令适用于只查状态、核对记录，不调用训练或外部 API。`--check` 只核对已经登记的实验，不会自动录入 962。

```bash
cd /media/data5/leizh/longdoc/longdoc
git --no-optional-locks status --short --branch
git --no-optional-locks log -1 --oneline
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 ../.venv_grpo/bin/python -B evaluations/record_results.py --check
```

若后续明确需要做本地单测，使用离线 CPU 环境。以下是测试命令备忘，本次交接没有重跑训练或测试。

```bash
cd /media/data5/leizh/longdoc/longdoc
CUDA_VISIBLE_DEVICES='' DS_ACCELERATOR=cpu HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  ../.venv_grpo_ds0199/bin/python -B -m unittest \
  training.docscope_grpo.test_{structured,quantity,hybrid,full_zero3,lora_bench,lora_zero2,pair_962,full_llm}
```

### 8.2 仅供用户手动操作的服务和训练命令

**以下是 DocScope 历史部署备忘。当前在线状态未知，无需因交接重启。** cn5 通过 SSH 本地转发访问 cn7 3090。Judge 默认 `http://127.0.0.1:28785/v1` → cn7 18785，别名 `p2-extract-v3`，上下文 16384。旧 `docscope-judge` 默认 4096，无法通过当前长回答预检。ColEmbed 默认 `http://127.0.0.1:28405` → cn7 18405。`DOCSCOPE_JUDGE` 必须含 `/v1`，另可配置 `DOCSCOPE_JUDGE_MODEL`、`DOCSCOPE_JUDGE_VERSION`、`COLEMBED_URL`。

服务确实未运行时，由用户在 **cn5** 的两个 tmux 会话分别执行。卡号 4、5 是 cn7 过往分配，先确认空闲。两个封装都含 SSH 隧道，tmux 用 Ctrl+B 再按 D 脱离。只缺隧道时按 [手册](docs/analysis/docscope_962_pair.md) 单补转发。

```bash
cd /media/data5/leizh/longdoc/longdoc
JUDGE_MAX_NUM_SEQS=24 bash training/docscope_grpo/start_cn7_judge.sh --extract 4
```

```bash
cd /media/data5/leizh/longdoc/longdoc
bash evaluations/agent/start_cn7_colembed.sh 5
```

cn5 的配对入口会做互斥和校验。下列三个模式独立选择。`--dry-run` 是本地计划检查，`--check-services` 会触发真实服务请求，最后一行无参数命令将**新开整轮训练**，自动后台化并打印路径。仅为防止误粘贴，后两条在示例中已注释。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_962_pair.sh --dry-run
# bash training/docscope_grpo/run_962_pair.sh --check-services
# bash training/docscope_grpo/run_962_pair.sh
```

**DocScope 任务已经完成，不需要补评。** 历史 `--resume-eval` 只补未完成评测，不支持从 296 恢复训练。`paired.lock`、`started`、`supervisor.pid` 均保留。此次 MMProLong 需要独立入口和输出目录。

## 9. 新会话具体待办

1. 阅读 [MMProLong 专项计划](docs/MMProLong_REASONER_RL_PLAN.md)，先看数据卡、导出脚本和已有训练输入，不重新下载。检查是否已有新会话生成的审计报告，按源哈希复用。
2. 先完成只读审计和示例核对，再讨论实际可用规模、OCR 路线及奖励。原始数据共 90,556 题，不能直接当作 90,556 条合格训练输入。尤其注意 List 的文本序列化、类型可信度、全局问题是否能由标注页独立回答。
3. 后续获准实现时，独立构建 MMProLong 适配层、筛选清单、版本化奖励和验证。保持 DocScope 结果、服务、检查点和 Locator 目录不变。所有 GPU 任务和下载均交给用户手动执行。
4. 新成绩先按 [docs/results.md](docs/results.md) 的同题双协议比较。脚本 `evaluations/record_results.py` 只更新原协议编号分项表和 TSV，双协议汇总需另行更新。记录模型、题集、输入哈希、失败率、随机种子及权重目录。
5. 长期研究仍关注实际 Agent 带来的证据缺失与干扰。缺少标注页不必然不可答。未来训练 Locator 时要检查 Reasoner 记忆泄漏，保留跨文档验证和完整证据下的可答性校验。现阶段不把这部分改动混入 Reasoner 数据扩展实验。

研究动机见 [Reasoner 与 Locator 规划](docs/analysis/reasoner_locator_rl_plan.md)、[12 月 17 日路线图](docs/analysis/reasoner_rl_roadmap_20261217.md)和[协议与采样分析](docs/analysis/reasoner_grpo_protocol_and_sampling_20261218.md)。历史计划不覆盖用户最新决定。
