# Qwen3.5-9B 多模态 Reasoner GRPO 系统审查与性能实验设计

2026-12-16 · cn5 · 8 × RTX A6000 48 GB · 第一阶段

本文配套 [手动基准命令与取数方法](reasoner_grpo_benchmark_20261216.md)。本次只读本地源码、日志、分片元数据和公开文档，只新增这两份文档。没有探测 GPU、启动服务或训练、安装依赖、下载权重或数据。命令尚未实机试跑。下文 **记录** 指可复查的日志或文件，**源码** 指当前安装包给出的执行路径，**估算** 指容量或时间代理，**待测** 指本次证据不足以确定。

## 1. 决策摘要

1. **先把 checkpoint 时间单列**。Full 重跑从训练子进程启动到结束 14,488.5 秒，其中 94 个 `step_time` 合计 9,283.5 秒。在 20、40、60、80 步保存之后，四个相邻日志间隔扣掉下一步自身时间，合计约 4,205 秒，约占总墙钟 29%。四个窗口内部的 335 个采样点均显示四卡同时 0%。单独关闭 CPU offload 无法消掉这部分时间。保留可恢复性，先做不保存的短基准和一次独立的 DCP 保存对照。
2. **先做 F0 → F1 → F2**。训练卡固定四张，后两组单独增加两张 rollout 卡，另给冻结的 Judge 一张。F1 保留 FSDP CPU offload，F2 才关闭。隔离推理显存有价值，但同步采样下训练卡会等待，推理卡也会等待。F2 每卡仅四类状态就约 35.05 GiB，还要验证 FP32 权重重建、激活和反向峰值。不能承诺 4 卡能跑通。
3. **LoRA 先验证梯度，再谈提速**。历史两卡日志里，仅后半批有非零优势的 23 步，主进程记录的梯度范数全部为 0。Full 成功重跑仅其余 rank 有信号的 38 步都非零。建议 L1 单训练卡 + 单服务卡作为参照，L2 只改增量同步，双卡先过跨 rank 正确性测试。
4. **另一个确定存在的开销是旧策略前向**。本机 Swift 4.5.0 即便单次更新仍对每个微批计算无梯度 old logp。参考模型前向已因 β=0 跳过。先计时，保留算法实现。
5. **速度决策同时看成本**。固定 16 条生成，若只算训练及 rollout，F1/F2 用 6 卡，要比 4 卡 F0 少用超过 1/3 时间才降低 GPU-hours。计入独占 Judge 则要求时间比低于 5/7。更快与更省卡可能给出不同选择。

## 2. 证据目录与历史基线

仓库根 `/media/data5/leizh/longdoc/longdoc`。相对路径缩写如下，依赖行号均以本地安装版为准。

|代号|路径|
|---|---|
|T|`training/docscope_grpo/`|
|S|`../.venv_grpo/lib/python3.12/site-packages/`|
|R|`S/swift/rlhf_trainers/rollout_mixin.py`|
|G|`S/swift/rlhf_trainers/grpo_trainer.py`|
|A|`output/docscope_grpo_hybrid/pair_20261215_231108`|
|B|`output/docscope_grpo_hybrid/full_20261216_161430_29650`|
|L|`A/train_b16/lora`|
|F|`/media/data4/leizh/docscope_grpo_hybrid/full_20261216_161430_29650/train_b16/full`|
|中断 Full|`/media/data4/leizh/docscope_grpo_hybrid/pair_20261215_231108/train_b16/full`|

训练入口见 T/`train.py:24–59`、`hybrid_pair.py:38–139,168–234,249–333`。以 A、B 的 `train_b16/plan.json` 还原实际命令，以 L、F 的 `args.json` 核对展开后的默认值。Git 头 `863ba13`，当前训练目录未跟踪，找不到逐个调整开关的提交链。T/README.md:47 记录了早期 pilot 的省显存方案，旧版动态采样与本次冻结计划不同。旧记录 [两轮 GPU 统计](docscope_grpo_hybrid_gpu.md)、[LoRA 评测和异常](docscope_grpo_hybrid_lora94_mmlongbench.md) 可供交叉核对。

**记录** A 的 Full 在 91/94 后停住。`A/train_b16/full.log` 和 `A/judge.log` 在 12 月 16 日 02:48 附近报 NCCL watchdog 长时间无进展，启动器也多次取卡信息超时。日志不能认定 OOM、IB 故障或某个 kernel 死锁。B 采用每 20 步可恢复分片、保留两份和末步 HF 导出，重跑完成。T/`full_retry.py` 和 `docscope_hybrid_plugin.py:17–38` 记录了行为。早期 `output/docscope_grpo_pilot/parse.log` 有 BF16 环境检查失败，`lora_20261215_100318.log` 有连续零梯度，均不足以证明关闭某个省显存开关会 OOM。在核查到的这些训练日志里，未发现逐项关掉 offload、启用图、开启 LoRA 热更新或改传输协议后明确失败的对照日志。

### 2.1 完成的两个训练任务

来源为 L、F 的 `logging.jsonl` 中包含 grad_norm 的 94 行、`rewards.jsonl`、A/B 的 `train_b16/resources.jsonl`、B 的 `train_b16/summary.json`。每轮只计一次，避免 completions 末行重复。LoRA 与另一个 Full 并跑，B 单独重跑，Judge 缓存冷热也不同。表中各列不能直接用于归因。

|记录或派生量|A LoRA|B Full|
|---|---:|---:|
|训练子进程墙钟秒，含启动和保存，不含 Judge 启动|7,690.63|14,488.50|
|墙钟秒/步|81.82|154.13|
|框架 step_time 均值 / 中位 / P95 秒|81.48 / 78.36 / 113.38|98.76 / 94.09 / 128.90|
|总生成数 / 输出 token 估计，按每步均长 ×16|1,504 / 218,945|1,504 / 175,404|
|端到端生成条/s，输出 token/s|0.196 / 28.47|0.104 / 12.11|
|只计训练卡 GPU-h / 每千条 GPU-h|4.27 / 2.84|16.10 / 10.70|
|各卡进程外采样峰值 MiB，按卡号|0–1 为 38,077、38,301|2–5 为 44,019、47,853、47,765、47,913|
|历史采样平均 GPU 利用率|约 52.8%|约 53.3%|
|Reward 记录累计秒 / 墙钟占比|345.4 / 4.49%|623.5 / 4.30%|
|均值 reward / grad_norm 中位数|0.8040 / 0.391|0.8461 / 13.399|
|全同分组 / 376|252，67.0%|290，77.1%|
|非零梯度步 / 94|53|60|

Reward 时间包含日志与等待口径的影响，不能当成专用 Judge 推理时间。前述 61.4% 是 A 中断的 Full。采样峰值含上下文、缓存和同卡其他进程，约十秒一次可能漏峰。`logging.jsonl` 出现的 68.41 GiB 等值不可当成单卡实占。未经分段，端到端 token/s 不能当作 vLLM 纯解码速度。

**保存间隔复算**　令 `C[i] = i × train_speed(s/it)[i]`。取 `C[i+1] − C[i] − step_time[i+1]`，四次分别约 1,143、1,046、1,012、1,004 秒，合计约 **4,205 秒**。例如 `B/train_b16/full.log` 第 20 步进度 35:20 后开始保存，第 21 步为 56:02，而其 step_time 仅 100.47 秒。这个差值含同步、清理、序列化、磁盘写入和计时边界，不能全归给磁盘。末次累计约 13,958 秒，至进程结束另有约 531 秒，也不能全归给导出。启动、保存、训练和退出需分别计时。

**整卡采样交叉验证**　用 B/train_b16/resources.jsonl 的 seconds 对齐以上间隔。为避开启动时差和边缘计算，对每个窗口取从 C[i]+150 到 C[i+1]−step_time[i+1]−30 秒的内部，四个近似范围为 2270–3233、5493–6360、8601–9433、11646–12470 秒。这些窗口内 **335/335 个采样点四张训练卡同时为 0%**，剩余 1,074 个采样点的四卡平均约 **69.90%**，全量 1,409 点简单平均 53.28%。与 summary 的 53.32% 略有差异，后者使用项目筛选口径。剩余窗口仍含启动、边缘等待和导出，不能当成纯计算利用率或优化后预测。可以确认保存附近存在大量空等，具体是存储、主机处理还是等待其他 rank，需在同盘同步记录写入吞吐、CPU 与 barrier。

**数据**　B/`fixed.audit.jsonl` 376 行，264 个不同问题，249 可答、15 不可答，112 次额外回放。输入审计 token 最小/平均/中位/P95/最大为 1952 / 3808 / 3810 / 5651 / 6120，图片为 1 / 2.57 / 2 / 6 / 9。合计 1,431,791 输入 token，重复四次为约 572.7 万逻辑 prompt token。实际预填充量须扣掉复用，审计计数与引擎展开结果要核对。B 与 A 均固定顺序，`fixed.jsonl` SHA256 为 `537b4401ebf4ee391bf8da1abb638607955a53f8f6b8ba510d15458fa37b3fd8`。新实验每次从相同来源复制 Judge 决策，禁止共用可写缓存。

## 3. 当前架构、参数与保留理由

```mermaid
flowchart TD
    A["固定 376 行问题与证据页、OCR、裁图"] --> B["TRL RepeatSampler 每题重复 4 次，每轮 4 组"]
    B --> C{"每次只看一条训练路径"}
    C --> D["LoRA 2 DDP，语言 Adapter，8 条/rank"]
    C --> E["Full 4 FSDP2，全模块，4 条/rank"]
    D --> F["每 rank 合并，加载同卡权重，再撤销合并，暂移模型和优化器到 CPU"]
    E --> G["CPU FP32 分片分组转 GPU，全 rank 重建，加载同卡权重"]
    F --> H["同卡 vLLM TP1，唤醒权重后同步，重置缓存，恢复 KV，采样"]
    G --> H
    H --> I["sleep 2，LoRA 恢复训练状态，汇总输出"]
    I --> J["各 rank 规则判断、相同请求查缓存、必要时调冻结 Judge GPU6"]
    J --> K["汇总奖励、异常整组隔离、编码、旧策略 logp、组内优势"]
    K --> L["当前策略前向与反向，DDP 累积 8 或 FSDP2 累积 4"]
    L --> M["裁剪、AdamW、清梯度，每轮一次更新"]
    M --> N["LoRA 末步 Adapter，Full 每 20 步 DCP 和末步 HF"]
    M --> B
```

图按职责归类。真实时序以 R:123–146,1181–1228、G:190–315,739–805 为准，唤醒 weights 在同步前，G 中编码和 old logp 先于最终优势写回。`T/hybrid_reward.py:91–204` 的 all_gather_object 汇总奖励和故障范围，不负责梯度归约。按 rank 调用同一 Judge，rank 0 记日志。计划保留项目的冻结数据、奖励、审计、恢复及导出，训练调度、分片、权重更新、采样、缓存重置均复用官方机制。

|当前配置与作用|历史理由、事故证据|建议、潜在收益与风险|
|---|---|---|
|Full FSDP2 full_shard，切分参数、梯度、优化器|pilot 已采用。选择它相对 ZeRO 的原始原因未知，未找到 DeepSpeed 失败记录。当前环境未装 DeepSpeed|保持作为对照。换 ZeRO 需另行验证算子、汇集、保存和恢复，未证明更快|
|Full cpu_offload=true|README 有省内存背景，具体初始阈值未知。未找到关闭后 OOM 的证据|F2 尝试省掉分片迁移和 CPU 更新，大幅增加训练常驻显存|
|Full sync_each_batch=true|T/hybrid_pair.py:123–130 明示约束累积显存。未发现反例日志|每个 micro 都归约。先保留，推迟通信可能保留整模型未分片梯度|
|Full reshard_after_forward=true，AC=true|压低激活和非分片驻留。逐项动机未知|保留。重计算和反向前重聚会耗时，全关可能 OOM|
|LoRA offload_model=true|在 rollout 窗口腾出基座和缓冲区空间。具体事故未知|独立服务关掉，预计减少每卡每轮约 35 GiB 双向复制。直接在同卡关会与 KV 争显存|
|LoRA offload_optimizer=true|同一窗口暂存 optimizer，独立理由未知|服务器模式关掉，收益相对小，约多占 0.16–0.32 GiB 状态|
|两组 colocate TP1|pilot 沿用，可同时在 2+4+1 卡运行。未找到 server 失败证据|拆开推理释放峰值，减少切换。付出独占卡、跨进程同步、图像序列化和等待|
|sleep_level=2|释放推理权重和 KV，明确触发重新同步。选择 2 而非 1 的历史对照未知|服务常驻用 0。1 可能备份权重到主存，2 不适合作为常驻基座增量对照|
|vllm_enforce_eager=true|跳过图捕获，初始原因未知，无本任务图错误证据|先保留，后单开捕获。可能加速 decode，增加冷启动、图内存和动态形状风险|
|vllm_enable_prefix_caching=false|禁用引擎前缀块复用，具体原因未知|只测试同版本同批复用，注意 GDN 对齐、缓存失效和同批未命中|
|vllm_enable_lora=false|默认走全权重，未发现本模型增量失败栈。Full 无 Adapter|L2 验证后再用，风险包括漏层、重复叠加、旧 Adapter|
|vllm_mm_processor_cache_gb=0|关闭多模态预处理缓存，初始原因未知|独立服务先试 2 再 4。占主存且每个进程可能各自持有|
|vllm_gpu_memory_utilization=0.53|推理实例内存预算约 25.4 GiB，来源未知，未见 0.54 失败日志|独占卡从 0.80 起，只有 KV、调度或抢占受限才增加。图、外部广播、临时权重需余量|
|NCCL_IB_DISABLE=1|关闭 NET 的 IB/RoCE 路径，原始原因未知，watchdog 无法证明 IB 故障|先保持，结合传输日志单独测自动选择。插件异常可导致初始化失败|
|NCCL_NET=Socket|指定网络后端，初衷未知|不直接关闭 P2P/SHM。对实际走 NET 的通信可能慢，需看每对卡连接|
|Full move_model_batches=8|按语言层分组重建以压低同步峰值，具体为何 8 未找到对照|保留，后测 4/8/16。过小可能 OOM，过大增加遍历、派发和等待，不减少总载荷|

历史未知项均不能以“曾经 OOM”作为结论。参考 [Swift 4.5 参数](https://swift.readthedocs.io/en/v4.5/Instruction/Command-line-parameters.html)、[vLLM 0.24 的 sleep 语义](https://docs.vllm.ai/en/v0.24.0/features/sleep_mode/) 和 [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

## 4. Full 的存储、同步和容量边界

### 4.1 CPU offload 路径与精度

**记录**　`B/sharded_fsdp2.json` 设置 `full_shard auto_wrap offload`、cpu_offload、cpu_ram_efficient_loading、reshard_after_forward、activation_checkpointing、SHARDED_STATE_DICT。`B/train_b16/full.log:165–166,300–303,437` 与此相符，Swift 的 offload_model 和 offload_optimizer 均为 false。F/checkpoint-94 八个 safetensors 的文件头有 760 个 FP32 张量，共 9,409,813,744 参数。F/checkpoint-80 的四个模型分片合计 37,644,041,184 字节，优化器分片合计 75,289,355,402 字节，DCP 元数据含 FP32 exp_avg、exp_avg_sq。保存文件包含少量序列化开销。源模型有额外 MTP 权重，估算训练范围以实际 checkpoint 为准。

**源码，高置信**　`transformers/training_args.py:2740,2844` → `accelerate/utils/dataclasses.py:2184–2191` → `accelerate/utils/fsdp_utils.py:813–897`。两个配置入口共同指向 PyTorch FSDP2 `CPUOffloadPolicy`。只关 Swift 的模型 offload 不会改变它。F2 必须去掉 fsdp 字符串的 `offload` 并设 cpu_offload=false。保留 cpu_ram_efficient_loading，它控制初始化。可对照 [Accelerate 插件](https://huggingface.co/docs/accelerate/v1.15.0/en/package_reference/utilities) 和 [PyTorch 2.11 fully_shard](https://docs.pytorch.org/docs/2.11/distributed.fsdp.fully_shard.html)。

|状态|F0、F1 默认路径|F2 预期|单卡估算，4 路|
|---|---|---|---:|
|可训练主参数|CPU 分片 FP32|GPU 分片 FP32|8.764 GiB|
|归约后、更新前的梯度|CPU 分片 FP32|GPU 分片 FP32|8.764 GiB|
|Adam 一阶、二阶矩|CPU 两份 FP32|GPU 两份 FP32|17.527 GiB|
|计算权重、归约缓冲|GPU 分组 BF16，按插件策略，部分 op 可升精度|同左|依模块、预取及并发而变|

`accelerate/utils/dataclasses.py:2137` 的混合精度策略给出默认 param/reduce dtype。`torch/distributed/fsdp/_fully_shard/_fsdp_param.py:395,440,783–787` 和 `_fsdp_collectives.py:603–636` 表明分片先上卡再转计算精度，归约输出转回原始 dtype 后卸载。`transformers/trainer_optimizer.py:202–208` 选择 torch.optim.AdamW(fused=True)，`torch/optim/adam.py` 按参数分配 moments，走 fused AdamW 路径。由分片位置推断优化器在 CPU 对本地 FP32 分片更新，没有引入 DeepSpeedCPUAdam，也没有证据显示每步把两份状态搬回 GPU。日志不能直接证明底层 dispatch 或每个梯度的 dtype。下一阶段在首次更新后记录去包装优化器类、param_groups.fused、DTensor.to_local() 的 device/dtype/numel、policy、归约 dtype 和 profiler 的 fused 算子与设备。

### 4.2 每轮搬运与包装

- 旧策略 no_grad 和训练 forward 每个 micro 都要让涉及的分片参与 all-gather。CPU 卸载下，每完整遍历一次，单 rank 的 FP32 H2D 量级 8.76 GiB。一般块 forward 后 reshard，反向前再取。反向 reduce-scatter 后每次约 8.76 GiB D2H，已有累积梯度时可能等待 CPU 累加。CPU optimizer 更新后下次按需取分片。四次累积并不让参数留在卡上四个 micro。
- **估算示例**　若每个 micro 覆盖两次正向和一次反向取权重，4 次累积约 105 GiB H2D 和 35 GiB D2H/rank/步，另有 rollout 同步取分片。尾部保留、视觉条件、预取、AC、重复调度都会影响实际字节。用 memcpy trace 校准，不能拿这个数直接除理论带宽当实测耗时。
- `transformers/models/qwen3_5/modeling_qwen3_5.py:816,1240` 默认 no_split 类为 Qwen3_5DecoderLayer 和 Qwen3_5VisionBlock。`accelerate/accelerator.py:1698,1732` 先 fsdp2_apply_ac 再 prepare_model，HF 常规 gradient_checkpointing 与 vit_gradient_checkpointing 关闭，避免两层重算。`accelerate/utils/fsdp_utils.py:850–887` 在逐块包装后还单独处理未绑权的 input embedding、尾部 final_norm + lm_head，尾部强制 reshard=false，根模块默认按 PyTorch 启发式。视觉 merger、patch embed 等剩余参数预计由根承接。不能把全局 true 解读为所有模块都 true。运行时按 FSDPModule 枚举实际单元和 AC 包裹层，检查每组 AG 调用数。
- 权重头估算单个 GDN 层 218,407,104 参数、Full Attention 层 209,723,904、视觉块 15,239,504，分别 24、8、27 层。视觉共 456,010,480。输入和输出各 1,017,118,720 参数，单个 BF16 约 1.89 GiB。层级包装适合作首个基线，视觉块较小，通信启动开销待测。避免直接全局禁用 reshard。无同步累积会改变分片梯度驻留，先保留 sync_each_batch。

### 4.3 rollout 权重重建是独立峰值

R:560–639,753–774,907–950,974–1054 与 `swift/model/models/qwen.py:1546–1547`、`swift/model/model_arch.py:577–585`。32 层按 8 组，每组 4 层。分组器另收集无层号的语言参数及 non_llm。按本版第一个 language_model 前缀匹配，lm_head 会落到另一组，预计共 10 个非空组，须以运行时 key 清单确认。每次策略刷新仍覆盖一次所有权重。每组遍历 state_dict，筛到本组的 DTensor 后每个训练 rank 都调用 full_tensor()。单个张量完整重建，分组限制同时保留的数量。训练 forward 的模块 AG、这里的逐张量重建、保存 HF 的完整导出是三条路径。

server 模式仅训练主进程向 rollout 发送。`swift/rlhf_trainers/utils.py:1407–1469,1680–1724` 按原 dtype 的字节视图 cat，默认 512 MiB 桶只按整张量分桶。一个 FP32 词表矩阵约 3.79 GiB，自成大桶，cat 仍可能产生同等大小临时副本。接收端也要接收并加载。`vllm_client.py:197–230,371–412` 和 `swift/pipelines/infer/rollout.py:119–162,268` 使用 HTTP 控制和单独通信组广播。按 FP32 来源，逻辑载荷约 **37.64 GB/次**，不等同于加载后的 BF16 显存或实际链路流量。DP2 时两个副本接收，链路字节取决于 NCCL 算法。调整 move_model_batches 影响同时驻留和派发，不能切碎超大单张量。

**估算**　F2 清梯度后主参数和双矩约 26.29 GiB，最大的 non_llm 组若含视觉和 lm_head，约 5.49 GiB，另有 3.79 GiB cat、DTensor 临时空间和通信上下文。若仍留有梯度再加约 8.76 GiB。反向阶段四类状态约 35.05 GiB，理论余约 12.94 GiB 给激活、组装、workspace、通信、CUDA context 和碎片。两相峰值应分别测，不能把所有数字相加。尤其要测第 2 次同步、Adam 状态首次建好后的反向、最长多图步、保存和恢复。F1 即使 CPU 卸载也有发送端和服务端临时峰值。

### 4.4 可行性排序

|方案|边界与判断|
|---|---|
|4 卡 FSDP2 + 2 卡服务|优先。F1 验证通信与兼容性后测 F2。独立服务先给 0.80，预留约 9.6 GiB 给外部临时量，但不是保证|
|8 卡 FSDP2 colocate|四类分片约 17.53 GiB/卡，清梯度后 13.15 GiB。同步期另有本地推理权重和重建，生成期约 25.4 GiB 引擎预算，仍需实测。每卡仅 2 请求，同组跨卡。8 卡都训练时无空卡放 Judge，需同配置外部 Judge，或另做固定回放。当前单机不满足原样对照|
|4 卡 ZeRO-3 + 2 卡服务|当前未安装。BF16 低精度分片、FP32 master 和双矩、梯度及通信桶约 35–39.44 GiB/卡量级，优化器和保留策略决定峰值。Swift 还要按组 gather。新环境单独验收，不给当前环境伪造可运行结果|
|4 卡 ZeRO-2|BF16 参数复制约 17.53 GiB + FP32 主分片与矩 26.29 GiB + 分片梯度 4.38 或 8.76 GiB，约 48.20 或 52.58 GiB，未计激活和桶。当前优先排除，特殊优化器或不同精度须另立对照|
|FSDP2 少量改变 reshard|先查尾部默认例外，确认余量后才考虑。全模型额外保留 BF16 完整参数可达约 17.53 GiB，不列入第一轮|

分片定义参见 [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/en/stable/zero3.html)。ZeRO 估算为假设下的并存量，不是该环境的实测或绝对下限。
## 5. LoRA 同步与梯度正确性

### 5.1 逐轮实际行为

L/checkpoint-94/adapter_model.safetensors 文件头表明 43,278,336 个 BF16 参数、248 对 A/B。相对包括 Adapter 的总量约 0.4578%。基座按训练内实际 9.4098B 的 BF16 权重约 17.53 GiB。每张 DDP 卡另有 Adapter 82.55 MiB、同精度梯度 82.55 MiB、若两份矩同精度则 165.09 MiB，四项合计约 330 MiB。若四项都是 FP32 则约 660 MiB。实际矩未保存，需读取 optimizer.state。还需加激活、DDP buckets、基座临时合并、视觉、KV 及框架缓存。归档 Adapter 的精度不单独证明传输精度。

|阶段|源码结论|
|---|---|
|L0 基线|R:643–658,974–1054,1181–1228。sleep=2 或未启用 vLLM LoRA 都会走 full。非 FSDP 的 PEFT 逐参数组合并，过滤 A/B，交给各 rank 自己的引擎 load_weights，finally 撤销合并。TP1 两个 rank 各自做一遍。此处通常为同卡读取和复制，没有强制经 CPU 转发全权重|
|临时卸载|R:1415 起、G:1834–1852。权重更新后模型参数、缓冲和优化器状态临时移到 CPU，推理 sleep 后搬回。它独立于前一步权重加载。仅基座双向约 37.64 GB/卡/步。显存峰值可能在训练基座与刚唤醒权重同时存在时出现|
|L1 独立全同步|去掉阶段卸载和 sleep。主进程将合并后的权重分桶广播，约 18.82 GB 逻辑载荷/次，外加 pack 和接收开销。不承诺比同卡 load 更快|
|L2/L3 增量|R:413–430,643–731,1045–1054。服务端声明启用 LoRA，首次传未合并基座及 Adapter，后续只传 Adapter。原实现仍在非 FSDP 训练 rank 做本地 merge → 提取 → unmerge。多训练 rank 也有本地工作，只有主 rank 向服务发。sleep=2 会使 full 路径重复，独立服务保持 0|

若保持 BF16，后续载荷 86.56 MB，约 **217.4 倍**字节差。若运行时 Adapter FP32 则 173.11 MB，约 108.7 倍。这个比例不代表加速比。常规 94 次同步按一次全量加 94 次 Adapter 约 27 GB，对照每轮全量约 1.77 TB，均按单发送端逻辑量，不含接收副本和本地合并。没有可用的历史分段耗时。测量必须记录上传前 dtype、numel、去重 key、cat 后字节、collective、加载结束确认及 rank 尾延迟，避免把重建与传输重复计入。

### 5.2 Qwen3.5 全模块兼容性

|训练目标|对数|vLLM 0.24.0 对照|
|---|---:|---|
|GDN 的 in_proj_qkv、in_proj_z、in_proj_b、in_proj_a、out_proj|24×5=120|in_proj_qkvz 的前三片及 z、in_proj_ba 的 b/a、独立输出|
|Full Attention 的 q_proj、k_proj、v_proj、o_proj|8×4=32|qkv_proj 和 o_proj|
|MLP 的 gate_proj、up_proj、down_proj|32×3=96|gate_up_proj 和 down_proj|

依据为 `vllm/model_executor/models/qwen3_5.py:283–293,450–459,564–570`、`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:566–610`、`vllm/lora/layers/column_parallel_linear.py:266–318`。本版有把 qkv + z 的两组 LoRA 展开到四个不等长切片的代码。vLLM worker 的 `swift/pipelines/infer/rollout.py:200–227` 支持张量形式更新，按版本选择原位加载或移除再添加。另见 S 下 swift/infer_engine/grpo_vllm_engine.py:27–33，只有 list_loras() 里包含预期 ID 才自动附加 Adapter 请求。即使服务宣称支持 LoRA，也要防止加载失败后回到基座。R:474–493 的多模态告警在 colocate 初始化路径，现有 Adapter 未覆盖 ViT。**静态上有对应路径，端到端支持仍待验收**。没有已重现的“不支持模块”或异常栈，因而也没有依据删层、修模型或升级版本。

验收建议先用已有非零 Adapter 和固定多图输入做离线推理对照。将 496 个训练张量全部映射到账，核对 A/B 顺序、切片宽度与 scaling=32/16。对同一段固定 continuation 比较合并版和热加载版的首 token top-k、逐 token logp、贪心输出，记录相同路径重复计算的自然数值噪声。依次验证基座 → Adapter A → 另一已知更新 B → A，两次 A 回到误差范围，B 对有变化的样本确实改变分布，所有 DP 副本一致。记录 unmerge 前后冻结基座的抽样误差，排除 BF16 重复合并漂移。不能要求不同 kernel 的随机采样逐字一致。若报错，保留版本、首个失败 key、shape、worker traceback，回到 L1，全保留 all-linear。

### 5.3 两卡 DDP 的优先检查

根据 T/hybrid_reward.py:177–196 的 rank 顺序将每步 16 行分组。LoRA 每 rank 8 行，Full 每 rank 4 行。组内分数有差异作为非零优势代理，结合 completions 中优势核对。历史结果如下。

|非零信号位置|LoRA 主日志非零梯度步/总步|Full 重跑|
|---|---:|---:|
|只有 rank 0|24/24|8/8|
|只有其他 rank|**0/23**|**38/38**|
|两侧都有|29/29|14/14|
|全部没有|0/18|0/34|

`transformers/trainer.py:1726–1775` 默认前七个 micro 在 no_sync，末个同步。应检查实际包装对象、前向是否穿过 DDP、no_sync 范围、最后一个 micro 的计算图、未用参数和日志采集时点。[PyTorch DDP 的 no_sync 约定](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync) 要求覆盖前向。主日志只能说明异常关联，不能断言 rank 1 没有训练或模型已分叉。FSDP2 结果支持正常归约的推断，但不能免检。

**第二阶段单独诊断**　复用固定生成及奖励，仅在诊断回放中安排 rank 1 有优势而 rank 0 全同分，再交换位置，保留每组四条。逐 rank 记录 DDP 类型、require_backward_grad_sync、micro index、优势、最后 backward 后裁剪前梯度 norm 和若干 Adapter 梯度校验值、step 后参数摘要。与单卡同批参考比对，梯度应按实际归约规则对应，DDP 复制参数更新后应一致。只在独立诊断中对比 sync_each_batch=true，禁止手工再 all_reduce 梯度。若没有通过，L0/L3 不作为有效科研结果。全同分步即使梯度为零，Adam 动量和 weight decay 仍可能更新参数。

## 6. Rollout、缓存与 Kernel

### 6.1 请求如何分配

G:175–214 委托 `trl/trainer/grpo_trainer.py:880–915` 重复输入，R:356–357 配置 **n=1**。一轮是四个问题各四条独立请求。R:1260–1356 里 TP1 colocate 各 rank 本地推理。按固定顺序 LoRA 每实例 8 条、Full 4 条，max_num_seqs 恰好等于名义请求数。实际并行还受 token 预算、分块预填充、encoder、KV 和长尾影响。服务器先 gather 再由主进程发送，`swift/pipelines/infer/rollout.py:748–761,1046–1068` 的同步引擎按 `swift/rlhf_trainers/utils.py:78–100` 连续分块。DP2 正常为 8+8，同组四条在一处，DP1 为 16。启动后要用 qid、request_id、replica_id 验证，异常重试或调度可能改变相邻关系。

**没有证据已共享整段 Prefill**。前缀关时重复请求通常独立处理。同一调度批里首条尚未产生可复用块，开启前缀也不保证命中 75%。多模态 key 要同时匹配模板、token、图像标识、处理参数和 Adapter。第二次及以后策略刷新不应复用旧表示。

|缓存|对象与生命周期|实验要点|
|---|---|---|
|Processor|主机预处理/mapper 结果与元数据，按图像等哈希，不能替代训练端图像打开、传输或编码|`vllm/config/multimodal.py:123–137` 默认 LRU 按进程重复，普通 API 近似预算为 C × (API 进程数 + DP)。Swift 同步 DP worker 拓扑不同，若 2 个副本各两份，2/4 GiB 可到 8/16 GiB。按 PSS 和实际命中计|
|视觉编码器输出|图像经视觉权重后的特征，受权重变化影响|Full 更新后必须重置，关注 encoder token 占用和复用|
|序列 KV 与 GDN state|运行中序列的注意力与递归/卷积状态|即使 prefix=false 也需要，容量决定并发和抢占|
|Prefix|复用匹配的已算 token 块与边界状态|比较 num_computed_tokens、cached_tokens、命中分母和 prefill 时间，不能用 processor 命中代替|

R:413–430、658–669、1224–1227 在连接时重置 MM cache，更新权重后清 prefix 和本版 encoder cache，sleep 前另清 prefix。检查服务端所有 worker 的完成回执和下一次关键 probe，部分 RPC 仅返回已收请求，不能把 HTTP 200 当成更新成功。`vllm/config/vllm.py:2141–2159` 的 align 模式要求 block_size 不超过批 token 预算、允许多模态分块、禁用 V2 runner。项目已设 VLLM_USE_V2_MODEL_RUNNER=0。`output/mmlongbench/qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3/server0/server.log:11,27,43–46` 记录旧评测 align 为实验特性，已有静态推理先例，仍需训练更新后验证。[vLLM 0.24 缓存配置](https://docs.vllm.ai/en/v0.24.0/api/vllm/config/)

### 6.2 容量、CUDA Graph 与吞吐

Qwen3.5-9B 的 `/media/data5/leizh/models/Qwen3.5-9B/config.json` 给出 8 层 Full Attention、24 层 GDN。TP1 BF16 的原始 KV 为 8×2×4×256×2 = 32 KiB/token。8 条 8192 token 约 2 GiB，16 条约 4 GiB。GDN 每层每个活跃状态若为 32×128×128 FP32 则约 2 MiB，另有宽 4 卷积保留 3 个位置、8192 通道 BF16 约 48 KiB，24 层合计约 49.1 MiB/状态。align 模式可能保留额外边界，实际还含混合缓存组、页填充、视觉预算和图池。不能把原始值直接换算成可用并发。`B/judge.log:41–45` 同基座实例实际 block_size=528，20.58 GiB KV 预算，估算 4096 长度并发 91.21，Judge 禁用图片，不能套用到 rollout。

专用卡起点 TP1 DP2、每副本 max_num_seqs=8、0.80。DP1 测 8 和 16，DP2 每副本只有 8 条时提升上限至 16 主要改变预留与调度。TP2 DP1 用 16 条，与 TP1 DP2 的 2×8 比较总并发。TP2 可能缩短单条长尾但引入层间通信，TP1 双副本有负载不均。0.80 / 0.85 / 0.90 分别约 38.4 / 40.8 / 43.2 GiB 目标，先看可用 blocks、等待、抢占、最大运行条数和权重打包峰值。0.90 下单一 FP32 词表桶已接近名义余量。

`vllm/v1/attention/backends/gdn_attn.py:82–83` 声明 UNIFORM_BATCH 图支持。A6000 Ampere 可以使用 CUDA Graph，混合模型、异形 prefill 和动态图片并非都能全图。`B/judge.log:13–16` 显示 eager 同时禁用了 compile 和 graph，因此 false 的实验是放开编译与捕获，需读日志确认实际 FULL/PIECEWISE/回退。未找到该训练必须 eager 的复现。独立服务、无 sleep、先全权同步条件下单测，记录冷启动、捕获后显存差、首轮与稳态速度、更新后输出。再分别试 Adapter 或 sleep，防止重建权重后图仍引用旧地址。图额外 GiB 无实测，不能预填数值。

### 6.3 依赖与计算路径

读取 S 中的 dist-info 和源码，没有导入 CUDA。ms-swift 4.5.0，torch 2.11.0+cu129，Transformers 5.12.1，Accelerate 1.15.0，TRL 0.29.1，PEFT 0.19.0，vLLM 0.24.0+cu129，flash-attn 2.8.3+cu.12.9.torch.2.11，flash-linear-attention 0.5.2，causal-conv1d 1.6.2.post1+cu.12.9.torch.2.11，Triton 3.6.0，CUDA runtime wheel 12.9.79，NCCL wheel 2.28.9，cuDNN 9.17.1.4。DeepSpeed 和 liger-kernel 未安装。运行时驱动、实际 dlopen 的 NCCL 和 kernel 要由人工日志确认。A/train_b16/lora.log 有 TRL 声明的 vLLM 测试范围止于 0.12.0 的告警，Swift 有自己的客户端和补丁，历史成功仅验证过当前 colocate 路径。

- **训练**　`transformers/models/qwen3_5/modeling_qwen3_5.py:66–75,217–222,420–425,471–535` 有 causal_conv1d_fn/update 与 FLA 的 chunk/recurrent 路径，缺少依赖时有 torch 回退。`swift/model/models/qwen.py:1392–1461` 对普通单序列保留原 forward，多序列或 SP 进入特殊路径。当前未见训练日志明确回退，也缺少 kernel trace。下次记录绑定函数的 __module__、is_fast_path_available 和实际算子。不能仅凭 flash_attn 参数判断全部层。
- **推理**　`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:24–48,150–228,1344–1378` 有独立 FLA、Triton 和卷积路径。SM86 自动选择预期为 Triton/FLA，`B/judge.log:25–29` 和旧 v5c 推理日志印证同机同模型有该路径，Judge 同时报告 FA2。训练时每个 rollout 进程仍需单独核验。
- **padding_free**　框架有多序列路径，当前 false，micro=1 几乎无跨样本 padding 收益。micro>1 后须验证 GDN 状态边界、position_ids、视觉网格、逐 token mask、logp 和梯度一致再试。暂不启用 Liger，G:1765–1769 的实现还有 padding_free 限制。
- **old/ref**　G:774–803 无条件计算 old_per_token_logps，beta=0 令 ref=None。G:1825 的 old_policy() 条件在当前配置应为 false，但没有在这段赋值前做门控。G:994 附近有 None 转 detach 的后备逻辑。理论上一次同步更新、参数无变化、相同 mask、精度、dropout 和模式时可复用当前策略的 detached logp。需验证逐 token 差异、比率、裁剪、梯度、rollout 校正及日志依赖，本轮不改，不能拿采样模型的 logp 直接替代。G:759,1561–1574 和 HF 模型:1832 已有 logits_to_keep+1 条件分支，记录真实 forward kwargs 和 logits.shape 确认 PEFT 后仍走命中。优化只缩小词表投影范围，仍需整段主干计算。
- **网络**　准备的人工命令见附录。初期维持原环境，查每个 communicator 的 P2P/IPC、SHM、NET/Socket、NVLink、PCIe 和 NUMA。仅 bootstrap 用 Socket 不代表数据走 Socket。独立服务额外建 PyNccl 组，优先考虑训练 rank 0 到 rollout 的链路。若实际走 NET，再单独测试去除强制 NET 或 IB 限制，不同时改卡号。

官方实现参照 [Swift GRPO 4.5 系列](https://swift.readthedocs.io/en/v4.5/Instruction/GRPO/GetStarted/GRPO.html) 的服务和 Adapter 示例，[官方 server 示例](https://github.com/modelscope/ms-swift/blob/main/examples/train/grpo/multi_node/server_multi_node.sh) 仅参考部署方式，[Qwen3.5 训练示例](https://swift.readthedocs.io/en/v4.1/BestPractices/Qwen3_5-Best-Practice.html) 仅参考模型路径。在线 4.5 页面标记 4.5.3，main 和 4.1 示例不是本机精确版本。未能从网页取到精确 tag 示例，具体参数以 S 内 4.5.0 实现为准。
## 7. 分阶段 Profiling 设计

### 7.1 轻量级

**已有能力**　G、R 使用 @profiling_decorator 和 profiling_context。`swift/rlhf_trainers/utils.py:565–594` 以 perf_counter 记主机耗时，只有主进程在启用 WandB 或 SwanLab 时上传，当前 report_to=none。没有证据说明历史数据已包含这些计时。沿用现有 step_time、日志、completion、rewards 和外部采样，先不连接外部追踪服务。附录命令可做第一轮粗粒度基准。**下面的新增观测点是下一阶段实现方案，尚未接入。**

建议在独立的本地插件用环境变量 `GRPO_PROFILE=off|light|trace` 控制。默认 off，按 rank 写各自的 JSONL。给原有方法加只读计时边界，保留原函数返回值、异常和上下文管理器，禁用时不调用任何事件。每条至少含 run、role、rank、pid、device、global_step、micro、policy_version、request_id、阶段、父事件、起止 monotonic_ns、CUDA event 毫秒、字节和样本数。用同机单调时钟关联进程。只汇总标量，不写原图或完整输入。每步采集 max_memory_allocated/reserved，并在下一轮重置峰值。独立进程用整卡采样复核。

|阶段|记录边界及口径|
|---|---|
|Data Loading|Trainer.get_batch_samples 及 next(iterator)，区分等待、预取和已加载时间。当前 workers=0|
|图像读取与处理|路径读取、PIL decode、模板 encode、processor、vLLM mapper 各自计时。按 qid 和图片 hash 记录数量、image_grid_thw，视觉 token 用各图片 t×h×w / spatial_merge_size² 并与展开后 image_pad 核对|
|权重同步|R._move_model_to_vllm 作父事件。拆 merge、state_dict、full_tensor、cat、vllm_client 更新、worker.load_weights/add_lora、process_weights_after_loading、清缓存。按 key 去重、dtype 和 numel 统计逻辑量，再看 trace 物理流量|
|Offload / Reload|R.offload_model/load_model/offload_optimizer/load_optimizer 各自记录。Full FSDP 分片复制在 forward/backward 内，不能把 Swift 的空计时当成没有搬运|
|Sleep / Wake|R._fast_infer 中围绕 engine.sleep、wake_up(weights)、wake_up(kv_cache) 和 aggressive_empty_cache 分别标记|
|Prefill / Decode|`vllm/v1/metrics/stats.py:185–267` 的 queue、first_token_latency、prefill_time、decode_time、num_computed_tokens、num_cached_tokens。vLLM 同步嵌入式引擎未必暴露 /metrics，优先用本版统计回调，缺项记 NA。TTFT 含排队不能直接当 prefill|
|Rollout|R._fast_infer 记录含同步总窗，R._engine_infer、_server_rollout 记录净请求窗，客户端序列化、传图、排队、聚合与 worker 分开|
|Reward / Advantage|G._compute_rewards_per_func、T/hybrid_reward.py 的 route、缓存、Judge 请求、重试与 all_gather_object 分列。G._compute_advantages 单独计时|
|Old / Reference|G._prepare_batch_inputs 内按调用点标记 old、ref，统计次数、形状和 no_grad。预期每轮有 old，ref 为 0 次|
|训练前向 / backward|G.compute_loss、实际 model.forward、Accelerator.backward、重算 op 归属反向。按有效 token、padding 后 token、视觉 token 分列|
|梯度通信|DDP all-reduce、FSDP reduce-scatter 和权重 AG 各自区分。轻量版只统计框架调用或等待，准确重叠与字节靠 trace，避免注册会改归约语义的 DDP hook|
|Optimizer|裁剪前后 norm、optimizer.step、scheduler、zero_grad。记录是否跳步，首次创建状态独立统计|
|Checkpoint|Trainer._save_checkpoint、Accelerate/DCP save、barrier、轮换删除、最终 HF 导出分别记录时间、文件字节、写盘与 I/O wait|

CPU 用 perf_counter_ns，CUDA 用当前流成对 Event，延迟一两步 query 已完成的事件，在采样窗口末尾统一回收。跨流 NCCL、异步复制和独立进程不能用主流事件的差值代替，未完成的事件延期而非逐阶段 synchronize。每阶段报告 rank 中位数、最大和最大减最小。总耗时取完整 step 起止与关键路径，不相加嵌套或重叠阶段。不同进程的请求耗时相加仅可表示累计工作量。

### 7.2 详细级与验收

- 按 [PyTorch 2.11 Profiler](https://docs.pytorch.org/docs/2.11/profiler.html) 的 schedule 模式每个 optimizer step 调一次 profiler.step，建议 wait=3、warmup=1、active=2、repeat=1。CPU+CUDA，按 rank 输出 trace。默认关闭 with_stack、record_shapes 和 profile_memory，另开短窗口做内存与形状分析。服务端 worker 另启同一 policy_version 窗口。需要更细的跨流时间线时再用机器已有的 Nsight Systems，避免两种 profiler 同时采集。仅为设计，未探测或安装工具。
- 详细 trace 查 FLA、causal conv、FA2、projection 形状、CPU fused Adam、H2D/D2H、NCCL AG/RS/all-reduce、PyNccl 广播、同步栅栏和 GPU 空洞。按 stream 计算通信与计算交集和暴露的等待时间，DCP 时另记录进程树 PSS/RSS、磁盘写入吞吐和系统 iowait。先各跑一次 off 与 light，报告自身开销，trace 数字不作为无探针成绩。
- 每卡 1 秒外部采集 used MiB、GPU% 和 W，按时间积分估能耗。每进程树 CPU 秒差/墙钟秒、PSS、主机可用内存、page faults，区分训练、服务、Judge。资源窗口与 rank 内计时对齐，初始加载和导出另报。
- 指标按相同窗口做总量除总时间。每步秒数用实际更新窗口，completions/s 用成功条数，净 rollout output tok/s 用实际生成 token 除净采样窗。Prefill 分逻辑、实际计算和缓存 token，训练 tok/s 为非 padding 输入加输出除训练 forward+backward 的墙钟并集，old 独立报。分开报 P50/P95 输入、输出、图数、视觉 token、截断率、同分组比例、隔离组、Judge 命中率和错误。前缀命中按总 hits/queries，分母零填 NA。每千条 GPU-h = 各角色分配卡秒之和 ÷ 3600 × 1000 ÷ 有效条数，另报不含独立 Judge 的成本。历史并跑 Judge 不得重复算两次。
- 任何非有限 loss/reward/grad、组顺序错误、隔离整组、服务未更新、持续全零梯度、OOM 或超时都应停止升级档位，保留首个异常。GRPO 组内中心化且 ratio 接近 1 时标量 loss 接近 0 可以正常，不能仅按 loss 大小判断更新。比较多次相同题序结果的配对差、P50、P95、输出长度与波动，短跑只用于排错。

## 8. 实验顺序

|优先级|实验|预期收益、成本和风险|
|---|---|---|
|P0|F0 无保存 vs 相同 F0 一次 DCP，并量末步导出|已有大时间间隔证据。先定位写盘、同步与清理。不要为速度直接放弃 94 步容灾|
|P0|L1、双卡梯度回放|单卡排除 DDP 因素，低实施成本，高正确性价值。L1 对 L0 同时改变布局，不可当作纯 server 收益|
|P1|F0 → F1 → F2|最直接回答是否值得分离与关闭 CPU offload。F1 改变副本数、预算和布局，衡量成套部署，F2 对 F1 才是单因素。F2 有较高峰值风险|
|P1|L1 → L2|减少同步字节的潜力最大。须通过全模块与更新校验，观察 Adapter 额外推理成本|
|P2|L0 → 两训练卡全同步服务 L1b → L3，另测 micro=2|双卡正确性通过后实施。L1b→L3 隔离增量。micro 增大可能减少 AG 和调度，可能增加 padding、显存和长尾|
|P2|稳定服务上逐项试图、prefix、MM、seq、预算、TP|先依据 trace 选最大瓶颈，避免不必要的组合测试|
|P3|F3/F4/F5|依赖、额外 Judge 或容量条件未满足，暂不启动。6+2 的 batch 24 另立基线，还要另找 Judge|

**冻结条件**　基座、题序、证据图与 OCR、奖励与失败处理、温度、学习率、分辨率、模块范围、GRPO 损失与优势、KL、G、同步采样和 16 条有效 batch 不变。Full 与 LoRA 的训练范围仍不同，不能把系统速度对照解读为模型能力的公平对照。全同分组继续保留，不开动态换题，不删旧 logp，不加入异步策略。同步独立服务下训练与生成仍轮流执行。

**决策门槛**　新布局必须通过更新与数据校验，至少走一次状态初始化后的同步，并覆盖最长文档、多图、保存与恢复。3 步 smoke 后用相同前 12 步，前 3 步只计冷启动，4–12 步做筛选。候选者重复至少两轮，轮换实验顺序。稳定后再做 94 步含保存与真实 GPU-h 的配对试验。可接受的显存余量以多次最坏窗口的实测峰值和波动确定。若 F2 失败，先定位首个峰值是初始加载、词表聚合、反向、optimizer 还是导出，再决定是否值得测分组或保留 offload。若 F1 已慢且 F2 余量不足，优先解决 checkpoint 和旧策略前向的计时问题。
