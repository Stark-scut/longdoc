# DocScope Locator GRPO

## 先准备 512 道训练题

在 cn5 选两张空闲 A6000。以下命令使用物理 GPU 0 和 1。每张卡启动前须空闲超过 47,000 MiB。脚本沿用本地 `../.venv_grpo_ds0199`，无需预先部署服务。该命令只筛题，不启动 Locator 训练。

~~~bash
cd /media/data5/leizh/longdoc/longdoc
bash training/locator_grpo/prepare.sh --gpus 0 1 --concurrency 48
~~~

1. 从 LoRA-962 实际训练过的 T1 记录还原 892 道独立可答题，共 265 份 PDF。使用合并的 checkpoint-458、v5c 提示、完整证据页图、OCR 及裁剪图。启动一个 vLLM 实例，TP=2，关闭 thinking，客户端与服务端的总并发上限均为 48。
2. 关闭 Reasoner 后用原 Hybrid Reward v2 判分。仅当文本或列表需要语义核对时，在第一张卡临时启动冻结的 Qwen3.5-9B Judge，最多 48 个并发请求。服务故障会中止筛选。只有最终得分为 1 的题进入候选池，少于 512 题时保留预测和判分文件并报错。
3. 释放 Judge 后，两张卡按 PDF 分工，用 NVIDIA ColEmbed 计算首轮 top-10。每份 PDF 的页面向量仅驻留内存，落盘保存排名。可用 `--colembed-url` 指定已有的完整 DocScope 索引服务，脚本会核对索引标识。
4. 目标为 224 道单页和 288 道多页题。按文档长度、首搜是否覆盖全部证据页、答案类型分层，优先选择历史 T1 与 T2 各至少 3/4 满分且能扩大文档覆盖的题。单类不足时从另一类满分题补齐，并在摘要中记录调整。全部 512 题用于训练，不划分验证集。筛选分数不用于报告泛化效果。

默认输出目录为 `output/locator_grpo/docscope_512`。中断后重复同一命令即可，逐题复用预测、按请求复用 Judge 缓存、按 PDF 复用检索排名。端口默认 18531 和 18532，冲突时用 `--port` 改起始端口。服务日志在 `servers/`，检索日志在 `search/`。只要输入和筛选条件一致，可以更换卡号或并发继续。可用 `--output` 指定新目录。

只有离线重放判分、检索排名和选题顺序全部通过后才写入 `summary.json`。其中 `eligible` 和 `selected` 分别统计满分候选和入选题目。训练输入 `fixed.jsonl` 只含问题和公开标识，参考页和答案保存在 `gold.json`、`answers.json`。`scores.jsonl` 保存所有判分，`selected.audit.jsonl` 记录每道入选题的证据、历史分数和首搜排名。

以下命令分别用于运行前核对本地元数据，以及运行后复核成品。两者仅用 CPU。

~~~bash
bash training/locator_grpo/prepare.sh --dry-run
bash training/locator_grpo/prepare.sh --verify
~~~

## 联合奖励

训练启动器读取 `--prepared output/locator_grpo/docscope_512` 时启用 `locator_joint_v1`。每条轨迹取 Locator 最后一次成功生成并执行的 `call_reasoner`，用同一次调用的回答与实际提交页计算 `0.5 × Hybrid v2 答案分 + 0.5 × Page F2`。只存储、从未主动提交或仅靠第 15 轮控制器代交均得零分。若代交前有有效提交，仍按此前最后一次有效提交评分。每条轨迹保留两项分数、来源和页码。离线检查从轨迹和 Judge 缓存重算，并汇报有效主动提交数。

## cn7 服务与 cn5 训练

以下命令都在 cn5 的 `/media/data5/leizh/longdoc/longdoc` 运行。每个服务使用独立的 tmux 窗口，训练期间保持 SSH 转发。已经运行的服务无需重复启动。ColEmbed 直接读取共享盘上建好的 DocScope 索引。

~~~bash
# cn7 GPU 7，转发至 cn5 的 28406
bash training/locator_grpo/cn7.sh colembed 7
~~~

LoRA-962 Reasoner 使用 cn5 的 28522，Hybrid v2 Judge 默认使用 `http://127.0.0.1:28785/v1`。下列两条命令仅用于补齐未部署的服务，Judge 需要额外一张空闲 3090。若 Judge 已在 cn7 的 18785 上运行，仅缺转发，可单独执行 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:28785:127.0.0.1:18785 leizh@cn7`。

~~~bash
# 分别在独立窗口执行
bash training/locator_grpo/cn7.sh reasoner 6
bash training/docscope_grpo/start_cn7_judge.sh --extract auto
~~~

服务就绪后在新窗口执行。检查会核对 `longdoc-lora458`、`p2-extract-v3` 和 ColEmbed 索引标识。训练入口在分配本机 GPU 前还会试查一次索引。`--cn7` 默认加载已核验的 `output/locator_grpo/docscope_512`，启用联合奖励，Locator 上下文为 32768 token，最多 32 张图。末两卡各运行一个独立 rollout 副本，其余卡训练。四卡时可改用 `--gpu-ids 1 5 6 7`，每步仍为 4 题、每题 4 条轨迹。

~~~bash
bash training/locator_grpo/cn7.sh check && \
bash training/locator_grpo/run.sh --cn7 --gpu-ids 0 1 2 3 4 5 \
  --steps 8 --output output/locator_grpo/rl512_s8
~~~

启动器依次生成 `rollout.log` 和 `train.log`，结束后自动写入 `summary.json`。先复查 8 步的 128 条轨迹，关注 `status`、`policy_submission_rate`、`context_limit_rate`、`mean_answer_score` 和 `mean_page_f2`。

~~~bash
bash training/locator_grpo/run.sh --check output/locator_grpo/rl512_s8
~~~

确认结果后，可保持训练卡数、代码和数据不变，从第 9 步接着训练至总计 128 步，覆盖全部 512 题。输出目录须为新目录。

~~~bash
bash training/locator_grpo/run.sh --cn7 --gpu-ids 0 1 2 3 4 5 \
  --steps 128 --resume output/locator_grpo/rl512_s8/trainer/checkpoint-8 \
  --output output/locator_grpo/rl512_s128
~~~

## 原 40 题两步短跑

固定 40 题来自 6 份 PDF，共 217 页，其中 21 题有多页标注。默认使用 Page F2 奖励，结果仅用于流程验证。题目来自本地 DocScope，未使用 XL-DocBench。

在项目根目录执行。脚本自动选择 ../.venv_grpo_ds0199，使用本地 ms-swift 4.5.0、vLLM 0.24.0+cu129 和 DeepSpeed 0.19.9。模型与数据均为离线模式。建议在 tmux 前台运行。

~~~bash
cd /media/data5/leizh/longdoc/longdoc
bash training/locator_grpo/run.sh --cpu-test
bash training/locator_grpo/run.sh --dry-run --gpus 6 --steps 2
~~~

这两条命令不会启动服务或 GPU 训练。CPU 测试使用真实的 Agent、DocScope 页面、Qwen3.5 处理器、xgrammar 和 ms-swift 组批代码，模拟模型生成、检索结果和 Reasoner HTTP 响应。另用随机初始化的小型 Qwen3.5 多模态模型对比原生 GRPO 与分块实现的动作 logprob 和 LoRA 梯度，覆盖 FP32 和 BF16。

以下命令会占用 GPU 0 到 5。省略 `--gpus 6` 时沿用四卡配置。第一次运行会建 ColEmbed 子集索引，后续按页面和模型指纹复用完整分片。启动器检查空闲卡及端口，分阶段启动服务，训练结束或按 Ctrl-C 时清理自己启动的进程组。

~~~bash
job="output/locator_grpo/smoke_$(date +%Y%m%d_%H%M%S)"
bash training/locator_grpo/run.sh --gpus 6 --output "$job" --steps 2
~~~

| 任务 | 六卡 GPU | 四卡 GPU | 配置 |
| --- | --- | --- | --- |
| Locator 训练 | 0、1 | 0、1 | Qwen3.5-9B，LLM LoRA r16、alpha 32，冻结 ViT 和对齐层，ZeRO-2 |
| 独立 swift rollout | 2、3 | 2 | AsyncLLMEngine，TP 1，每卡一个副本，每个副本最多并发 8 条序列 |
| 冻结 Reasoner | 4 | 3 | LoRA-962 合并模型，上下文 32768，并发 4，关闭 thinking |
| 索引与检索 | 5 | 3 | NVIDIA ColEmbed 4B，建完索引退出编码进程，再启动查询服务 |

按空闲 48 GB 卡配置。Reasoner 的 vLLM 显存比例为 0.62，使用 output/docscope_grpo_962/pair_20261218_154754_872356/eval/lora/model，启动前核对来源 lora/D2/trainer/checkpoint-458 和适配器哈希。训练只更新 Locator。

六卡模式将同时运行的 Agent 上限从 8 提高到 16。两种配置的训练端都对每张卡一次处理一条完整轨迹，梯度累积 8 次。ZeRO-2 保留每卡的完整基座。扩充采样卡数不会增加训练卡的可用显存。

两种配置都保留 16384 token 的多轮上下文。训练插件在完整的多模态前向之后，根据实际 loss mask 选出所有 Locator 动作的预测位置，每次最多对 256 个 token 计算词表分数，反向时逐块重算。旧策略和当前策略使用相同的位置与温度。未指定 PyTorch 分配器配置时，仅训练进程使用 `expandable_segments:True`。可在 train.log 搜索 `Locator pre-backward`，查看每条轨迹的总长度、从首个动作开始的长度、动作 token 数和显存占用。完成更新后的显存峰值记录在 trainer/probe.jsonl。

## 日志与验收

启动器打印 OUTPUT 目录。需要另开终端看进度时，先把 job 设成该目录。根据启动阶段查看 index.log、search.log、reason.log、rollout.log 和 train.log。运行结束会自动核查并写入 summary.json。也可以离线复查。

~~~bash
bash training/locator_grpo/run.sh --check "$job"
~~~

- run.json 保存本次配置、命令和输入指纹。fixed.jsonl 只包含问题与公开标识。参考页单独保存在 gold.json，只有训练端奖励函数和离线检查读取它。
- trainer/probe.jsonl 记录每步两个 rank 的奖励、优势、梯度、权重摘要、耗时和训练卡显存，以及逐轨迹的搜索候选、动作、读页、提交、错误和停止原因。trainer/completions.jsonl 可查生成文本。
- 每步 4 题，每题 4 条轨迹。两步应有 32 条轨迹。核查组内奖励差异、非零梯度、两卡一致性和每步一次合并权重同步。每个 rollout 副本都单独回答固定提示词，同一次更新后发送的权重摘要与各副本的响应摘要均发生变化才计入 observed_policy_changes。服务端探针只提供行为证据，无法证明所有参数逐字节相等。
- verified 表示本次运行观察到了读图、提交、组内奖励差异、参数更新和后续同步信号。inconclusive 表示证据不足，例如第一步所有组同分，或只有最后一步发生更新。优先检查 mixed_groups、stop_reasons、with_images 和 with_reasoner_submission。令牌、梯度、数据顺序或断点检查失败会报错。

## 续跑到第 10 步

总步数上限为 10，刚好覆盖固定 40 题。每 5 步和最后一步保存可恢复断点。两步短跑的断点如下。续跑使用新输出目录，保留原始记录。

~~~bash
bash training/locator_grpo/run.sh --gpus 6 --steps 10 --resume "$job/trainer/checkpoint-2"
~~~

恢复使用 resume_from_checkpoint，核对数据、代码、版本和权重来源，检查 trainer_state、ZeRO-2 模型及两份优化器分片、LoRA 和两个 rank 的随机状态。加载后核对 LoRA 摘要及步号，恢复首步重新同步新建的 rollout 服务。第 3 步应使用从零计数的第 8 到 11 号题。每题每个采样分支和轮次使用固定种子，异步调度和 GPU 数值差异仍可能改变实际轨迹。

## 可选的分进程启动

需要分别看管服务和训练时，在第一个终端运行以下命令，等待它打印对应的 train.sh 命令。另一个终端在同一项目根目录执行第二条命令。训练结束后在第一个终端按 Ctrl-C。输出目录必须是新目录。若默认端口 18521、18522、18523、51253 冲突，在启动服务时加 --port-offset 100 即可。

~~~bash
bash training/locator_grpo/rollout.sh --gpus 6 --output output/locator_grpo/manual --steps 2
bash training/locator_grpo/train.sh --output output/locator_grpo/manual
~~~

## 与推理流程的衔接

- 每条轨迹独立运行 agent.loop.Agent。沿用首轮 ColEmbed top-10、search、read_page、store、call_reasoner 和原来的第 13 至 15 轮约束。固定工具说明保证历史前缀一致，xgrammar 按每轮的可用工具、强制调用和页码枚举约束 XML 输出。控制器代交和 Reasoner 回复都不计入 Locator 动作。
- Locator 开启 thinking，试跑将每轮生成限制为 1024 token，整条输入与输出合计最多 16384 token，最多 16 张整页图。超过预算时停止并保留已采样动作。训练端按有序页码还原图片，保留重复读页，避免跨进程广播 Base64。逐轮比对提示词、生成 ID、图像网格、M-RoPE 位置、实际 loss mask 及 logprob。
- 训练使用同步 GRPO，温度 0.8，学习率 1e-5，beta 为 0。每步在训练端合并 LoRA 并通过 ms-swift 把权重传给独立服务，再解除合并。临时奖励为最后一次成功调用 Reasoner 时实际交付的 0 基页集合与参考页的 F2，未提交为 0。仅追加到记忆但未提交的页面不会获得奖励。检索服务异常会中止批次。
