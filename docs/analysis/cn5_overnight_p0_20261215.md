# cn5 过夜任务交接｜实验 C、训练数据、Reasoner GRPO

制定于 2026-12-15，时区 Asia/Shanghai。本文是一份待执行的计划。收到用户要求按本文执行的指令后，在 cn5 开始工作。无需依赖原会话。

## 1. 目标与优先级

三个 P0 都要推进。先做资源检查和小样本验证，能并行的 CPU 工作同步推进。有可用 GPU 时优先验证实验 C 和真实的多模态训练更新，避免全量 OCR 长时间独占资源。

| 任务 | 要交付的结果 | 验收依据 |
|---|---|---|
| P0-1 实验 C | 只在最后三轮启用收尾控制，回放 98 题，资源允许时跑完 859 题 | 早期请求一致性测试、轨迹、逐题得分、与基线及 A/B 的配对分析 |
| P0-2 数据 | 复用 DocScope，下载微软 XL-DocBench，整理四类 Reasoner 输入 | 文档级划分、来源与去重清单、数据文件、质量报告、下载及 OCR 进度 |
| P0-3 训练 | 用 Qwen3.5-9B、ms-swift、LoRA、GRPO 训练独立 Reasoner | 真实多模态样本、奖励测试、1～3 次有效更新、可重新加载的 checkpoint。验证通过且资源允许时扩展到 30～100 步 |

不要将跑通脚本等同于完成训练，不以某个 ACC 作为停止条件。遇到单项阻塞时继续其他任务。保留原始结果，实验 C 之后暂不开始新的提示词搜索或 Locator RL。

## 2. 工作区与第一轮检查

在同一台 cn5 主机上操作。以下定义适用于 Bash。下文未标明前缀的相对路径均以仓库根目录为准。

```bash
export W=/media/data5/leizh/longdoc
export R="$W/longdoc"
export PY="$W/.venv_grpo/bin/python"
export MODEL=/media/data5/leizh/models/Qwen3.5-9B
export OCR_PY=/media/data4/leizh/anaconda3/envs/paddleocr_vl18/bin/python
cd "$R" || exit 1
hostname
date
git status --short
git rev-parse HEAD
df -h "$W" /tmp /dev/shm
nvidia-smi --query-gpu=index,uuid,name,memory.free,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
"$PY" -B -c 'from importlib.metadata import version; print({p:version(p) for p in ["torch","ms-swift","vllm","transformers"]})'
"$PY" -B -c 'import torch; print(torch.cuda.is_available(),torch.cuda.device_count())'
curl -fsSI --connect-timeout 10 --max-time 30 https://huggingface.co/api/datasets/microsoft/XL-DocBench
```

先向用户简报 GPU 可见性、网络、存储和权限。上一个 Codex 会话能读写仓库，但看不到 NVIDIA 设备，也无法从命令行连接 Hugging Face。新会话重新实测，区分沙箱不可见和物理 GPU 繁忙。若 HEAD 请求不受支持，可用 GET 验证。没有权限时记录阻塞，提供供用户在 cn5 执行的启动命令，继续离线任务。不要绕过权限或假定持久目标会改变环境权限。

- 检查实际文件和未提交改动。原工作区已有大量修改，保留现有文件、实验快照、模型、环境和其他用户的任务。不执行清理仓库、重置、覆盖旧结果、推送或上传数据。
- 参考 [A/B 结果](agent_locator_ab_v5c_20261214.md)、[基线分析](agent_v5c_full_system_20261214.md)、[RL 研究计划](reasoner_locator_rl_plan.md)。早期计划中的协议接入进度已有变化，以当前代码和最近的冻结运行配置为准。
- 用独立输出目录、唯一运行 ID 和锁。保留配置、实际命令、版本、随机种子、数据哈希、PID、日志及恢复信息。中断后先查存活进程和已有产物，避免重复启动。

## 3. 共享 GPU 和磁盘调度

监控范围仅限 cn5 物理 GPU 0～6。最多同时使用 3 张，计入检索、评测、OCR、rollout 和训练。不要根据旧截图直接选择 GPU 4。

1. 每 30 秒查询一次空闲显存、利用率和计算 PID。默认要求单卡空闲显存超过 47,000 MiB、利用率低于 5%、无其他计算任务，持续至少 180 秒。用 GPU UUID 对齐物理编号。无法确认占用时暂缓分配。
2. 本任务按 GPU 加锁，启动前再次查询，检查端口。按进程设置 CUDA_VISIBLE_DEVICES，核对实际设备。别人的任务可能随时启动，本地锁不能独占共享卡。若出现争用，停止派发新任务，必要时保存并安全退出自己的任务，释放显卡。只清理经 PID、启动时间及命令核实的本次进程组。
3. 没有卡时继续写代码、整理数据、下载和做 CPU 测试。单卡可先做适配后的 RL 冒烟。若回放需要实时检索，只有在能复用经核验的同索引服务或经实测可安全运行时才安排单卡回放。两卡可部署一张检索、一张 Agent。三卡可部署一张检索、两张 TP1 Agent。训练与评测按资源错峰，启动训练前释放不用的服务。
4. 再查磁盘，上一会话工作盘剩余约 93 GB。工作盘始终预留至少 30 GB，另查临时盘。按小批估算下载、图片、OCR、索引和 checkpoint 增量。预计越界时停止新增大文件，保留断点和待办。优先复用文件和路径引用，避免重复复制大模型。不要删除旧数据腾空间。
5. 为长任务实现可以独立运行的后台监控和恢复入口，记录状态和心跳。检测到进程失败时记录原因，修复后有限重试。驱动不可见、权限或凭证缺失时不要空转。不要依赖聊天连接维持已启动的进程。

## 4. P0-1 实验 C

**问题**　A 与 B 消除了空记忆，但改变了早期行为。原基线进入第 14 轮的 87 题，A 净增 16.92 题分，其余 772 题净减 15.31 题分。C 用来检验仅改变收尾能保留多少收益。

| 对照 | 目录 | ACC | 未评分 | 带全标注页请求 / 838 |
|---|---|---:|---:|---:|
| 原始基线 | `output/agent/cn5_col3_agent4_locator_v2_reasoner_v5c_extract_v3_c24` | 56.13% | 67 | 598 |
| A | `output/agent/cn5_locator_ab_v5c_c24/A` | 56.31% | 30 | 628 |
| B | `output/agent/cn5_locator_ab_v5c_c24/B` | 55.93% | 31 | 645 |

### 实现要求

- 阅读 `agent/loop.py`、`agent/status.py`、`agent/tools.py`、`agent/cli.py`、`agent/config.py`、`agent/launcher.py` 和 `evaluations/agent/run_locator_ab.py`。用独立开关及独立输出目录实现 C，保留原有基线、A、B 行为。现有 A 的 `--reserve-store-round` 从第一次请求就改变状态提示，不能直接拿来作为 C。
- 以基线 `run_config.json` 和快照为准。保持 Locator v2、Reasoner v5c、Extract v3、初搜、思考预算 4096、Locator 输出上限 8192、15 轮、原检索模型和索引不变。每卡 TP1、并发上限 24，若资源要求调整则记录。检索目录为 `output/agent/indexes/nemotron_colembed_vl_4b_v2`，模型为 `/media/data5/leizh/models/nemotron-colembed-vl-4b-v2`。数据根目录为 `$W/aaai_commit/data/mmlongbench`。
- 第 1 轮仍由控制器初搜。直到第 12 轮决策结束，所有模型可见的提示词、状态、候选信息、工具和协议与基线一致。用相同历史输入做请求级回归测试，区分请求一致与模型生成波动。
- 准备第 13 轮请求时才切换状态，明确最后一次读新页的机会。之前没有成功读页时强制 read_page。第 14 轮禁止 search 和 read_page，仅允许 store 和 call_reasoner。记忆为空且已有读页时强制 Locator 从已读页选取证据。无读页时记录原因，不伪造存页。第 15 轮控制器只提交尚未评估的非空记忆，不增加第 16 轮。保留正常提前结束。

### 评测与验收

1. 先跑 CPU 单测、干运行和题集校验。参考 `tests/test_agent_locator_ab.py`、`tests/test_agent_final_reasoner.py`。旧的 `evaluations/agent/replay_locator_budgets.py` 针对另一批题，只作实现参考。
2. 用 `output/agent/locator_ab_v5c_analysis/replay_ids.json` 中的 `baseline_reached_r13` 取 98 道题。用最新有效基线轨迹恢复第 12 轮结束后的 history、已读页、记忆版本、上次 Reasoner 结果、工具计数、纠错状态和图像引用。同一历史分别回放旧策略与 C，只替换应当改变的下一轮状态。校验恢复后的基线请求与原日志一致。恢复不了的明确列出，不能用从头重跑冒充同历史回放。
3. 资源允许时从头运行完整的 859 题，独立记录结果。98 题是诊断集，不与旧答案拼接作为全量结果。统一按 859 题计分，未评分记零。另按 838 道有效标注题统计搜全、读全、存全、带全请求、带全且满分。
4. 报告 ACC、F1、满分、单页和跨页、未评分原因、原本空记忆的 52 题、原本到第 14 轮的 87 题、其余 772 题、额外页数和 token 成本。配对对比三组历史实验，单列相同 Reasoner 消息下的得分变化。可参考 `output/agent/locator_ab_v5c_analysis/audit_ab.py`，另写新输出，避免覆盖历史分析。

## 5. P0-2 数据准备

### DocScope 先行

数据位于 `$W/aaai_commit/DocScope`，另有 `$W/DocScope` 官方代码，区分两套版本。旧版有 273 份 PDF、1,124 题、14,013 页 OCR 缓存、989 道完整对齐记录。先查 `benchmark.json`、`benchmark_ocr_aligned.json`、`benchmark_ocr_alignment_report.json`、`stage2_blocks_cache.jsonl`、`page_cache`、`visual_crops` 和相关清单。

- 复用已有 PaddleOCR-VL 1.5 结果，核对物理页编号、图像尺寸、OCR 块、crop 所属页和事实支持关系，复查语义异常、几何强制对齐和缺图。仅对确有缺失或质量问题的内容补做 OCR，写到新目录。
- 读取 `output/agent/rl_design_audit/docscope_legacy_exposure.csv` 和 `docscope_legacy_pilot_pool.csv`。旧 dev 去掉与 test 共文档的部分后，已有 351 道对齐候选，涉及 113 份文档，其中可答跨页 205、单页 122、全局不可答 24。67 道跨页题可供初筛，仍需核对文档级旧训练暴露。
- 先按文档去重并划分训练与内部验证，固定种子，保留划分清单。优先将未见文档留作验证，报告旧 SFT 题目和文档重叠、跨数据集重复以及各步剔除数量。327 道可答题是划分前的候选上限。只用训练部分采集训练轨迹。DocScope test、MMLongBench-Doc 和 XL-DocBench 均不进入本轮训练或奖励调参。不得加载旧 SFT 适配器。

### XL-DocBench 下载与 OCR

从[微软官方数据集](https://huggingface.co/datasets/microsoft/XL-DocBench)获取公开版。论文版为 1,519 题，公开版预期 1,345 题、292 份文档，其中 1,191 道单文档和 154 道跨文档。记录下载 revision 和实际统计，遇到新版差异单列。

1. 建议用 `$W/aaai_commit/data/XL-DocBench/`，按 original、documents、paddleocr18、processed、reports 分开。下载原始标注、manifest、官方评分代码和说明，固定版本，先审查代码再运行。
2. PDF 需从 `data/documents.jsonl` 里的原始公开链接获取。遵循来源条款，低并发、失败退避、断点续传、去重。验证实际 PDF 格式、哈希、可打开性、页数和标注范围。记录失效、无权限、版本漂移和下载失败的 URL。不要绕过访问控制或重新分发材料。
3. 使用发布的 `evidence_pages` 核对 PDF 一基页号再转零基，另存原始页号。跨文档使用文档 ID 和物理页号联合定位。优先完成单文档部分，保留跨文档和不可答样本。不要将部分下载成功的子集当成完整基准。
4. 使用 `$OCR_PY` 和 `$W/paddleocr/batch_paddleocr18.py`。脚本移动过，显式指定 `--input-dir`、`--output-dir`、`--model-cache /media/data5/leizh/models/PaddleOCR`、`--backend native`、`--workers-per-gpu 1`、`--gpus` 加实际分配的物理卡号。先 dry-run，再试少量长短文档。验证每页 JSON、图像和裁剪图映射，估算全量开销后分批执行。禁止沿用默认 GPU 6、7。若磁盘或时间不足，交付已完成清单与续跑入口。

### Reasoner 样本构造

先从可核验的 DocScope 训练样本做小批配对输入，以便尽早启动训练测试。并行准备 DocScope 专属 ColEmbed 索引和 Agent 数据适配，不能复用 MMLongBench 的页面索引或评分器。先冻结 A 版 Locator，采集每一次实际 call_reasoner 前的记忆，包括 insufficient 前后变化。真实轨迹优先，受控构造补充不足，统计来源和状态分布。

| 类别 | 证据状态 | 第一轮使用 |
|---|---|---|
| T1 | 完整证据 | 约 40% |
| T2 | 完整证据加少量干扰页 | 约 60% |
| T3 | 缺失关键事实 | 构造、验证、暂不训练 |
| T4 | 缺失关键事实并含干扰页 | 构造、验证、暂不训练 |

优先选择真实误存页、检索高排名候选、同实体不同年份或指标页，同时保留简单随机对照。检查替代证据和事实支持，不能把超出标注的页一律判成干扰，也不能将所有缺标注页都判成 insufficient。存疑单独隔离。全局不可答与局部证据不足分开。

保留样本 ID、文档 ID、原题、划分、来源、状态、实际输入页和顺序、页面图像及 OCR/crop 引用、轨迹与轮次、标注与评分规则。训练消息只呈现线上能看到的内容，答案、事实标注、样本类型和奖励字段置于模型输入之外。同一道题的各类变体必须同属一个划分。

## 6. P0-3 多模态 Reasoner GRPO

在 `training/reasoner_rl/` 增加独立实现，含数据转换、奖励插件、配置、启动脚本、测试、评测和 README。先核对 `$W/grpo_test/` 和 `training/grpo/`。已有 GSM8K 示例只用于参考环境和插件接口，旧脚本硬编码其他 GPU 与模型路径，不能直接启动。

1. 使用本地 Qwen3.5-9B 基座，冻结 Locator，只更新新的 Reasoner LoRA。复用 `agent/prompts/reasoner_v5c.txt` 和 `agent/reasoner.py` 的页面渲染顺序、图像、OCR、crop 和输出协议。用同一真实样本比较训练前的模型输入与在线请求，检查图片占位符、页号、数组边界、截断、标签泄漏。超长输入先隔离，不能悄悄截掉关键证据。
2. 训练阶段直接解析单个 JSON 对象。可答要求 analysis、status、answer，标量为字符串，列表为字符串数组。证据不足要求 analysis、status、非空 missing 字符串数组。直接核验结构化候选，不额外部署抽取 LLM。最终完整 Agent 评测保留 Extract v3，另报直接判分结果。
3. 第一轮只用可核验的 T1、T2。初始奖励为正确 1，可靠部分分按任务规则取 0～1，错误或充分证据下拒答 0，格式非法 −0.1。校验数字单位、容差、百分数、列表顺序与重复元素。自由文本无法稳定判分时先排除。奖励测试覆盖正确、错误、空答案、伪造字段、错类型、截断、拒答与奖励投机。
4. 起始参数为 BF16、LoRA rank 16、学习率 1e-6、每组 4 个生成、温度 0.8、梯度检查点。每组固定同一问题与同一份证据。按实测显存调整上下文、批量、梯度累积和 rollout 方式，记录改动。训练采样温度与正式评测配置分开。
5. 先跑 CPU 测试和少量真实多模态生成，确认有非零组内奖励方差。再做 1～3 次优化器更新，检查梯度与损失有限、LoRA 参数实际变化、权重同步、保存和重新加载。用保留验证样本比较更新前后。若全组同分，先检查数据难度、采样和判分，别直接扩大训练。
6. 验证通过且资源充足时扩展到 30～100 步。记录显存峰值、速度、有效组比例、奖励分布、JSON 合法率、正确率、错误拒答率、T1/T2 分组表现。出现非有限数值、持续 OOM、奖励崩溃或明显格式退化时停止本次扩展，保留最近可用检查点和排障记录。

## 7. 交接与停止条件

在 `docs/analysis/` 新建 `cn5_p0_progress_20261215.md` 和 `cn5_p0_report_20261215.md`，每完成一个里程碑更新进度。代码、数据产物、日志与模型权重分别放入仓库实现目录、数据目录和独立输出目录。不要覆盖本文和历史报告。

最终报告必须逐项区分已验证、运行中、未执行和受阻，附绝对路径、复现命令、运行时长、指标及样本数。仍在运行的任务附 PID、GPU、日志、进度查询、安全停止和断点续跑命令。对未完成事项列出具体原因、已尝试措施和最短恢复步骤。

持续推进到目标完成、用户指定预算耗尽、用户要求停止，或所有剩余事项都被实际权限、资源或依赖阻塞。若只缺空闲 GPU，保留有明确状态和停止方式的等待任务。没有真实推理、下载或权重更新证据时，明确写出尚未完成。
