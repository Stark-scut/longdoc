# DocScope Reasoner 小规模 GRPO

仓库根目录为 `/media/data5/leizh/longdoc/longdoc`。以下命令均在该目录运行。使用独立的原始 Qwen3.5-9B 基座，不加载旧适配器。运行前检查 GPU、内存和磁盘。启动器在启动瞬间检查每张卡空闲显存超过 47000 MiB、利用率低于 5%、无计算进程。进程间的锁仅对本模块有效。请遵守节点的资源分配规则。

## 扩展数值奖励与 BM25 干扰页

新数据在 `output/docscope_grpo_598/bm25/`。使用 `--quantity-bm25` 同时选择这份固定顺序的数据和 `docscope_quantity_v2` 奖励。省略该参数沿用原有训练路径。支持 `full`、`full_llm`、`p3` 和单卡 `lora`。本轮使用 DocScope Dev 230 题与 Test 368 题，来自 227 份文档，未按 OCR 对齐状态过滤。DocScope Test 已参与训练集构造，不能再作为独立测试。

| 题目 | 独立题数 | T1 完整证据 | T2 完整证据加一页 | 合计 |
|---|---:|---:|---:|---:|
| 原规则可判的整数、小数、百分比 | 421 | 421 | 408 | 829 |
| 新增金额货币 93 题和单位量级 84 题 | 177 | 177 | 177 | 354 |
| 总计 | 598 | 598 | 585 | 1183 |

每题保留全部标注页。T2 用问题查询同一 PDF 的 OCR 和裁剪图描述，沿用 Full-211 的 BM25。依次跳过标注页、没有有效文本或正分的页以及拼接后超过 8192 输入 tokens 或 12 张图的页，选排名最高的可用页。非标注页也可能含有有用证据。13 道没有合适候选的题只保留 T1。固定种子 20261215 打乱一次，训练时关闭再次打乱与动态换题。

奖励只检查 Reasoner v5c 输出，题目与参考答案通过 `solution` 传给奖励函数。合法且答案正确得 1，合法但错误或声明证据不足得 0，协议错误得 -0.1。旧题保持原有判分。扩展题按完整字符串精确换算，区分币种、正负号、百分比与百分点。允许等价量级和明确单位换算，如 `190 bps` 等于 `1.9 percentage points`。题目未指定量级时，`36 million US dollars` 接受 `36 million` 和 `36000000`，拒绝 `36`。规则不从分析段挑数字，不调用 Judge。

- `train.jsonl` 与 `train.audit.jsonl` 按行对应。审计文件含题号、原始分区、标注页、实际输入页、额外页的 BM25 名次与分数。页码从 0 开始。
- `manifest.json` 保存数据指纹及无法构造 T2 的原因。`swift_check.json` 记录 ms-swift 实际编码长度。
- `extended_gold.csv` 列出 177 道新增题的标准答案及换算值。`reward_check.json`、`dev_replay.csv` 与 `dev_disagreements.csv` 记录历史回答回放及与已有 Judge 缓存的分歧，供人工复查。Judge 判断可能有误。

数据已生成。以下命令只在需要重建时运行，会覆盖同名产物。依赖 `output/analysis/docscope_answer_types/dev_test_8192_candidates.csv`、现有页面和 OCR 缓存。最后一步还需要已有的 Dev 生成记录。

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
  py=../.venv_grpo/bin/python
  "$py" -B -m training.docscope_grpo.docscope_pages
  "$py" -B -m training.docscope_grpo.prepare_quantity
  "$py" -B -m training.docscope_grpo.check_quantity
  "$py" -B -m training.docscope_grpo.audit_quantity
)
```

以下示例只检查启动参数。指定 `--steps 1183` 对应按计划遍历一次，每步一个输入、四个生成。默认 3 步用于短测。8192 是输入上限，另留 1024 个生成 tokens。实际显存与训练稳定性需要短测验证。

```bash
../.venv_grpo/bin/python -B -m training.docscope_grpo.train full_llm \
  --gpus 4,5,6,7 --quantity-bm25 --steps 1183 --dry-run
```

## 方案 C 的四卡 Full-LLM ZeRO-3 短测

在 cn5 运行一次即可。启动器自动转入后台，固定执行 5 步，结束后不会接着跑完整训练。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_full_zero3_smoke.sh --gpus 4 5 6 7
```

- 启动器用 `../.venv_grpo_ds0199`。先检查 4 张卡、主机可用内存和导出空间。单个 CPU 进程会编译或复用 CPUAdam 并验证一次小张量更新。这时日志显示 `GPU []`，四卡训练还没开始。随后再次检查显卡并启动四个训练进程。追加 `--dry-run` 只检查文件并生成计划。
- 每张卡同时承担训练和本地 vLLM 采样，TP=1，sleep level 2，无需独立 rollout 或 Judge。语言模型和输出头全参数更新，冻结视觉编码器和对齐模块。ZeRO-3 将 BF16 参数分片放在 GPU 上，CPUAdam 在主机侧更新。ms-swift 的 `offload_model` 和 `offload_optimizer` 均关闭，它们只控制采样阶段的临时搬运。学习率 1e-6，梯度检查点使用非重入模式。
- 使用 D2 短测的前 20 个输入。每步 4 道题，每题生成 4 次，每卡微批量 1，梯度累积 4 次。第 2 步有 8175 token 输入，第 4 步有 12 张图的输入。沿用 `docscope_quantity_v2` 和 v5c 协议。短测用于排查显存、同步和导出问题，准确率不能代表完整训练效果。
- 终端打印 `PID`、`OUTPUT` 和查看日志的命令。中止时使用 `kill -TERM <启动器PID>`。在输出目录查看 `cpuadam.log`、`train.log`、`resources.jsonl`、`quality.jsonl` 和 `trainer/probe.jsonl`。连续 30 分钟没有新完成的训练步会触发超时。
- 仅第 5 步导出完整模型到 `/media/data4/leizh/docscope_grpo_598/<运行目录名>/checkpoint-5`，不保存优化器。以 `summary.json` 的 `status` 为准。通过需要四卡权重抽样一致、跨步看到更新、实际梯度有效、输出结构完整、视觉和对齐权重未变。若仅出现抽样未变化，先查各组奖励、梯度和导出结果。三个抽样矩阵不能覆盖所有权重。

## 四卡 Full-LLM ZeRO-3 正式训练

在 cn5 上把 `smoke` 指向本次短测打印的输出目录。可以在短测期间执行一次，启动器在后台等待，最长等待一小时。只有相同 GPU、数据源、奖励、提示词和 ZeRO 配置的短测通过导出检查，才会检查显卡并启动正式训练。如果短测失败，启动器将错误写入正式训练的 `summary.json` 并退出。请勿手动终止排队所依赖的短测。

```bash
cd /media/data5/leizh/longdoc/longdoc
smoke=output/docscope_grpo_598/full_llm_zero3_smoke_20261218_003413_3505734
bash training/docscope_grpo/run_full_zero3.sh --full-run --gpus 4 5 6 7 --after-smoke "$smoke"
```

已验证短测且四张卡空闲时，可省略 `--after-smoke "$smoke"` 直接启动。两种方式只选一种。追加 `--dry-run` 只生成计划。正式训练从原始 Qwen3.5-9B 权重重新开始，使用与 D2 LoRA 正式训练相同的 1183 条样本，末尾重复第 1 条补足最后一组，共 296 步、4736 个回答。沿用短测的学习率、训练范围、ZeRO-3 分片与同卡采样。仅在第 296 步保存模型，目录位于 `/media/data4/leizh/docscope_grpo_598/full_llm_zero3_296_<时间>_<PID>/checkpoint-296`，中途中断没有可恢复的训练状态。

## 四卡 ZeRO-2 LoRA 正式训练

在 cn5 仓库根目录执行。脚本使用 `../.venv_grpo_ds0199`，在后台启动本地 Swift rollout 并通过健康检查后启动训练。GPU 0、1 更新 Qwen3.5-9B 语言模型的 LoRA，GPU 2、3 各运行一个 TP1 的 vLLM 副本，冻结 ViT 和对齐模块。端口从 18796、51246 开始，遇到占用会自动尝试下一对。显式指定 `--port` 和 `--group-port` 时固定端口。无需启动远程 Judge。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_lora_bench.sh --train-zero2 --gpus 0 1 2 3
```

- 正式训练只运行 D2。追加 `--dry-run` 可在 CPU 上检查文件并生成计划。把 `--train-zero2` 替换成 `--sync-test` 则只跑 D2 五步，不保存权重。用启动器打印的 `tail -f` 命令看进度。中止时用 `kill -TERM <启动器PID>`，启动器会清理本次训练与 rollout 进程组。
- 保留 BM25 全部 1183 条的原始顺序，末尾重复第一条 T1，避免采样器舍弃最后三条。原文件保持不变。输出目录的 `fixed.audit.jsonl` 记录源行号和 `padding`，可用于复现实验。每步 4 条输入，每条生成 4 个回答，两卡各 1 条回答累积 8 次。共 296 步、4736 个回答。第 204 步同一道题的 T1、T2 分别成组。
- 延用 D2 的同步采样、ZeRO-2、非重入梯度检查点、LoRA rank 16、alpha 32、学习率 1e-5、seed 42、beta 0 和 `docscope_quantity_v2`。不做 CPU offload 或动态换题。每步检查样本顺序、权重同步次数、全量适配器哈希、三块 LoRA B 矩阵的重建梯度和独立计算的跨卡均值。抽样相对误差上限为 5%。
- 输出目录为 `output/docscope_grpo_598/lora_zero2_<时间>_<PID>/`。查看 `D2/train.log`、`D2/rollout.log`、`D2/resources.jsonl` 和 `D2/trainer/probe.jsonl`。训练期间约每 5 秒记录四卡的显存和利用率。第 74、148、222、296 步保存到 `D2/trainer/checkpoint-<步数>/`。仅导出适配器和配置等元数据，不保存优化器状态，无法精确断点续训。
- `D2/quality.jsonl` 记录每步训练采样的严格正确率、宽松正确率、格式合规率、合法 insufficient 比例及组内奖励有差异的占比。宽松指标额外接受外围有说明文字且只有一个可解析协议对象的回答，仍用同一数值规则，绝不反馈给更新。结束时按步去重、核对原始奖励、追加输出长度与截断率，校验四个适配器，汇总到 `summary.json` 的 `D2` 中。分阶段指标来自不同训练输入，模型选择仍需独立评测。

## 历史 DDP 四卡 LoRA 短测

在能直接使用 GPU 的 cn5 终端运行。脚本自动在后台依次执行三组，启动时检查空闲 A6000，不足四张就退出。也可把 `--auto` 换为 `--gpus 4 5 6 7`。追加 `--cases L2` 可单独重测 L2。L2 使用本机回环地址，默认端口 18786 和 51236，可用 `--port` 和 `--group-port` 更换。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_lora_bench.sh --auto
```

启动时打印 PID、输出目录和查看日志的命令。后台启动成功后还需要查看日志确认四张卡通过空闲检查。需要中止时用 `kill -TERM <启动器PID>`。测试结束或失败会清理该组启动的训练及推理进程。失败组单独记录，后续组重新检查卡状态。未发现连续 30 分钟内有新的训练步时，监控程序会结束当前组。

| 组 | 训练卡 | 单独推理卡 | 全局回答数/步 | 累积步数 | 每步输入数 | 20 步总回答数 |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 4 | 0 | 4 | 1 | 1 | 80 |
| L1 | 4 | 0 | 16 | 4 | 4 | 320 |
| L2 | 2 | 2 | 16 | 8 | 4 | 320 |

三组都从基座开始，冻结视觉和对齐模块，仅更新语言 LoRA，G=4，micro batch=1，学习率 1e-5，不保存 checkpoint。L0/L1 沿用训练卡上的 vLLM、模型和优化器卸载、sleep level 2。L2 由脚本启动两个 TP1 的 Swift rollout 副本，训练卡关闭阶段性卸载，采用同步全量权重刷新。L1 与 L2 同时改变了卡数分配、推理部署方式和卸载配置，结果衡量组合差异。

数据取自 BM25 固定序列，短测副本第 5、13 个位置分别换入最长输入和图片最多的长输入。仅在奖励字段中增加 `bench_row` 用于跟踪行号。原训练文件、模型输入和奖励计算保持不变。

- `output/docscope_grpo_598/lora_bench_*/plan.json` 记录启动参数、设备和文件指纹。目录下每组都有 `train.log`、`resources.jsonl`、`trainer/probe.jsonl`。L2 另有 `rollout.log`。
- 每步记录各 rank 的奖励、优势、裁剪前梯度及更新后参数的 SHA-256，并检查所有可训练张量的一致性。摘要或样本顺序不一致立即结束当前组。检查本身会引入额外的 GPU 到 CPU 传输及同步，结果只适用于同样开启检查的测试。
- 总目录 `summary.json` 每完成一组就更新。先检查 `status` 和 `other_rank_signal_steps`。后者表示 rank 0 无有效优势、其余 rank 中存在有效优势的步数。若为零，原先的异常场景仍未在这组触发。自然采样无法保证覆盖。校验一致也不能单独证明每个 rank 对平均梯度的贡献比例。
- `steady` 排除前两步预热，`shared_rows_5_to_20` 对齐相同输入。比较 `completions_per_s`、`output_tokens_per_s`、`gpu_hours_per_1k` 和峰值显存。主机计时存在嵌套，例如 `_fast_infer` 包含权重同步，不应相加。没有采样时利用率为空。短测不用于评估最终 ACC。

离线检查无需占用 GPU。

```bash
bash training/docscope_grpo/run_lora_bench.sh --gpus 0 1 2 3 --dry-run
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 ../.venv_grpo/bin/python -B -m unittest training.docscope_grpo.test_lora_bench
```

## 原始小规模实验数据

已生成 `output/docscope_grpo_pilot/`。依赖已有 `output/cn5_p0_20261215/data/docscope/split.jsonl` 和 `online/build.json`。需要重建时先确认没有正在读取这些文件的任务，重建会替换本模块的数据文件。

```bash
py=../.venv_grpo/bin/python
"$py" -B -m training.docscope_grpo.prepare
OMP_NUM_THREADS=2 "$py" -B -m training.docscope_grpo.check_inputs
PYTHONPATH=tests "$py" -B -m unittest test_docscope_grpo -v
```

仅保留旧 DocScope dev 中可答、证据页对齐通过、格式为数字或百分比、图文长度符合预算的样本。训练与验证按文档隔离，旧 SFT 的暴露标记在 audit 文件里。内部分组不能当作官方独立测试。T1 保留全部标注页，T2 增加一页同文档、与问题词汇匹配的非标注页。它可能仍有帮助。此处没有使用真实 Agent 轨迹。每条输入复用在线 Reasoner v5c 提示词和页面渲染，含整页、OCR 和可用 crop。只将 messages、images 作为模型输入。solution 是奖励字段。

| 集合 | 文档 | 问题 | T1 | T2 |
|---|---:|---:|---:|---:|
| train | 64 | 111 | 111 | 100 |
| validation | 8 | 11 | 11 | 9 |

严格检查单个 JSON 对象、字段次序及非空字符串。正确数字奖励 1，支持规范千分位和小数等值，百分号需与参考一致。错误或在可答输入上拒答为 0，格式错误为 −0.1。该规则只用于数字起步实验，不替代 DocScope 官方评分。真实收益需扩大验证集，并检查两类输入分别的表现。

## GPU 利用率

直接用 `train.py` 运行 LoRA、全参数、P2、P3、P4 或换种子复跑时，启动器会自动监控指定的物理 GPU。命令保持不变，`--dry-run` 不采样。训练日志的 `Run directory` 指向本次输出目录。

- `resources.jsonl` 每约 5 秒追加一行，记录时间、相对秒数和查询时长。每张卡的数组依次为显存占用 MiB 与整卡利用率百分比。查询失败会记录 `sampling_error` 并重试。
- `resources_summary.json` 在训练子进程退出后写入，包含退出码、成功与失败采样数、各卡平均利用率、采样显存峰值和所有卡的平均利用率。仅统计成功采样的算术平均，无读数时为 null。统计区间包括模型加载、训练、保存和子进程退出，外层权重校验不计入。进程被强杀时可检查已落盘的明细。
- 配对训练由 `benchmark.py` 统一采样，避免每个子任务重复查询。Hybrid 和独立 rollout 入口保留已有的 `resources.jsonl`，位置见各自启动说明。

## 执行

先在一张空闲卡上跑 LoRA，再在四张空闲卡上跑全参数。默认各 3 步。下列 GPU 编号仅为 cn5 的分配示例。若实验 C 仍在运行，等待它释放 2、3、4、5 号卡。附加 `--dry-run` 会输出命令，不分配设备。训练建议后台运行并保存日志。

```bash
cd /media/data5/leizh/longdoc/longdoc
out=output/docscope_grpo_pilot
log="$out/lora_$(date +%Y%m%d_%H%M%S).log"
nohup ../.venv_grpo/bin/python -B -u -m training.docscope_grpo.train lora --gpus 0 --steps 3 >"$log" 2>&1 </dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```

```bash
cd /media/data5/leizh/longdoc/longdoc
out=output/docscope_grpo_pilot
log="$out/full_$(date +%Y%m%d_%H%M%S).log"
nohup ../.venv_grpo/bin/python -B -u -m training.docscope_grpo.train full --gpus 2,3,4,5 --steps 3 >"$log" 2>&1 </dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```

同一输入每组 4 条生成，每步名义上 1 组，组内全同分时动态重采样，最多重试 3 次。温度 0.8，最大生成 1024 tokens，beta=0。ms-swift 使用同卡 vLLM 采样。LoRA 冻结视觉塔与投影层，用 rank 16 和学习率 1e-5。全参数放开语言、视觉和投影模块，使用 FSDP2、CPU offload、激活检查点和学习率 1e-6。全参数更慢且消耗更多主存、存储。预检要求主机至少 210 GiB 可用内存、工作盘剩余至少 76 GiB。预检不能保证峰值显存够用。

训练输出为 `runs/<模式>_<时间>_<PID>/checkpoint-<步数>`。只保存末步模型，未保存优化器，不能原样断点续训。扩展到 30 步会从原始基座重新开始。不要连续写出多个大检查点造成磁盘耗尽。检查训练日志里的生成内容、组内奖励差异、grad_norm 和最后的 `Update verified`。若奖励全同或梯度全零，优先核对输出和样本难度。脚本对 LoRA 检查 B 矩阵是否有非零项，全参数检查语言层、视觉塔和投影模块是否各有权重变化。权重更新不等于验证集提升。

## 训练前后验证

用相同的 20 条输入和贪心生成做快速诊断。每条命令单独运行。训练后用日志末尾的实际 checkpoint 目录替代示例路径。输出见 `output/docscope_grpo_pilot/eval/`。直接评测结构化数值和格式，不调用 Extract。最终完整 Agent 的 MMLongBench 评测仍保留 Extract v3。

```bash
../.venv_grpo/bin/python -B -u -m training.docscope_grpo.evaluate --gpu 0
../.venv_grpo/bin/python -B -u -m training.docscope_grpo.evaluate --gpu 0 --checkpoint /path/to/checkpoint-3
```

启动前经 CPU 检查的数据加载、模板与命令行解析不能代替真实 GPU 验证。两组使用独立学习率、不同并行度和动态重采样，适合验证训练可行性。若要隔离参数更新范围的贡献，还需固定训练样本顺序和采样预算、多随机种子并单独调学习率。

## 同时对比 LoRA 与全参数

全量对比时将下面的 `--steps 32` 替换为 `--steps 211`。当步数等于训练集行数时，完整保留 train.jsonl 的顺序及同一题的不同证据版本，跳过小规模实验的单文档限额。当前两组各用 64 份文档的 111 道独立问题，共 111 条 T1 和 100 条 T2，每组计划生成 844 个回答。仍关闭动态换题。只有末步保存 checkpoint。

```bash
cd /media/data5/leizh/longdoc/longdoc
out=output/docscope_grpo_pilot
log="$out/pair_$(date +%Y%m%d_%H%M%S).log"
nohup ../.venv_grpo/bin/python -B -u -m training.docscope_grpo.benchmark \
  --lora-gpu 0 --full-gpus 2,3,4,5 --steps 32 >"$log" 2>&1 </dev/null &
echo "PID=$! LOG=$log"
tail -f "$log"
```

加 `--dry-run` 可生成样本并检查两条训练命令，不启动 GPU。对比入口从既有 train 的固定顺序中交替选取 T1、T2，每份文档只取一道题。32 步对应 32 份文档、每组 128 条生成。关闭动态换题和打乱，保留组内全同分的步骤。原有单独运行的 train 命令仍默认动态换题。两组均从原始基座启动，学习率、视觉冻结策略和硬件配置不同。并发会共享 CPU、内存和 I/O。比较的是两套实际配置的表现。

启动前检查合计 260 GiB 可用内存和 80 GiB 剩余磁盘，这是本入口的预留策略。首行记录独立目录 `output/docscope_grpo_pilot/comparisons/pair_*/`。训练进度见其中的 `lora.log` 和 `full.log`。每 5 秒采集一次 GPU 整卡已用显存、利用率和训练进程树的主机 PSS，写入 `resources.jsonl`，可能遗漏短暂峰值。结束后按模式记录资源、GPU 小时、非零梯度步数、组内奖励有差异的步数、权重检查结果和稳态步耗时中位数（排除第 1 步）。墙钟时间从启动子进程到检测其退出，包含启动、保存和权重校验，单独统计 Swift 的训练循环时间。若一组失败，另一组继续。

两组都退出后按顺序使用各自第一张 GPU 评测成功的 checkpoint。忙卡会导致对应评测失败。使用同一验证文件哈希的已有基座结果。检查 `summary.json` 中的 `matched_prompts`、`training`、`validation` 和 `gain_pp`。matched_prompts 比较 Swift 记录的提示文本序列，图片由同一份 fixed.jsonl 引用。验证指标仅为当前数字奖励规则的命中率，单位和百分号判分仍需复核。不要把 11 道验证题的变化当作泛化结论。

## 六卡 Full-LLM 与远程 Judge

这个入口只更新语言模型和 lm_head，冻结视觉塔和 merger。沿用 pair_20261215_231108 的固定输入与 Judge 缓存，从 Qwen3.5-9B 基座开始。4 张卡做 FSDP2 训练，2 张卡做 TP1 DP2 的同步 Swift rollout，训练卡和服务卡按传入顺序分组。cn7 不需要有新训练代码，只需要同路径下的模型和 .venv_grpo 环境。

在 cn5 的独立 tmux 窗口进入仓库，启动前台 SSH 隧道与 cn7 Judge。默认自动挑选空闲的 RTX 3090。需要指定卡时，在脚本名后加卡号。SSH 主机名默认 leizh@cn7，可设置 JUDGE_SSH_HOST。隧道从 cn5 回环地址 28765 转到 cn7 回环地址 18765。保留该窗口至训练结束，结束后用 Ctrl+C 停止 Judge 和隧道。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/start_cn7_judge.sh
```

在 cn5 另一窗口启动后台任务。训练入口等待 Judge 最多 15 分钟并验证正反两次判分，然后检查卡、启动两张卡上的 rollout、验证引擎和世界大小，最后启动训练。若要先做三步无模型导出的测试，加 --smoke-only。正式命令从头训练 94 步，不自动重复短测。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_full_llm.sh --gpus 2 3 4 5 6 7
```

- 入口打印 PID、日志和跟踪命令。输出根为 output/docscope_grpo_hybrid/full_llm_<时间>_<PID>，启动日志在该目录同名的 .log，子目录存 plan.json、fsdp.json、train.log、rollout.log、resources.jsonl、summary.json。停止任务用 kill -TERM 加启动器 PID，启动器只回收本次创建的训练与 rollout 进程组。
- 模型输出为 /media/data4/leizh/docscope_grpo_hybrid/<相同运行名>/full_llm/checkpoint-94。训练时保留奖励、每步日志和 timings_rank*.jsonl 主机侧分段耗时。各阶段含异步提交与重叠，不能将时长直接相加。末步导出后核验语言层确有更新、所有视觉权重和偏置与基座数值相同。
- 仅最后一步写出完整 HF 模型，不写中间 checkpoint、Adam 状态或 RNG 快照。中断需要重跑，不能用该目录精确续训。最后一次聚合和导出仍会耗时。旧版 run_hybrid_full.sh 的分片恢复策略保持原样。
- 训练显存不足可单独增加 --cpu-offload。rollout 图捕获或前缀缓存不兼容可单独增加 --safe-rollout。远端网络短时故障会重试，持续无法连接时各 rank 在奖励汇总后共同报错。仅检查计划时加 --dry-run，不调用 GPU、服务或网络，输出使用新目录。
