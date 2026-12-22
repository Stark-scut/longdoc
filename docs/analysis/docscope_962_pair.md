# DocScope-962 训练和 MMLongBench-Doc 双协议评测

## 在 cn5 启动

先保持 cn7 的 ColEmbed、Qwen3.5-9B 和相应 SSH 隧道在线。在 cn5 执行一次即可。命令会检查两个服务和 0–6 号 GPU，然后在后台启动两组任务。7 号卡掉线后，启动脚本已改为七卡配置。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_962_pair.sh
```

可以单独运行以下两项检查。第一项只使用 CPU 和本地数据。第二项访问已部署的服务，检查 Judge 别名、上下文和 ColEmbed 索引标识，还会用第 23 步曾经失败的列表请求实测 Judge。正式启动时也会自动执行第二项检查。测试使用临时缓存，判决不会写入训练奖励。

```bash
bash training/docscope_grpo/run_962_pair.sh --dry-run
bash training/docscope_grpo/run_962_pair.sh --check-services
```

| 服务 | cn5 默认地址 | cn7 默认端口 | 要求 |
|---|---|---|---|
| Judge | `http://127.0.0.1:28785/v1` | 18785 | `p2-extract-v3`，冻结的 Qwen3.5-9B，建议 16K 上下文 |
| ColEmbed | `http://127.0.0.1:28405` | 18405 | 与 C8192 相同的 MMLongBench 索引 |

用 `start_cn7_judge.sh --extract` 和 `start_cn7_colembed.sh` 从 cn5 启动服务时，原有会话已包含转发。只在对应转发缺失且服务已在 cn7 默认端口运行时补建相应隧道。

```bash
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:28785:127.0.0.1:18785 leizh@cn7
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:28405:127.0.0.1:18405 leizh@cn7
```

如果部署时使用了其他端口或模型别名，可以在启动前设置 `DOCSCOPE_JUDGE`、`DOCSCOPE_JUDGE_MODEL`、`COLEMBED_URL`。Judge 地址要含 `/v1`。旧的 `docscope-judge` 默认只有 4096 上下文，无法通过本次长回答评分预检。

### 第 23 步的列表判决错误

在 `pair_20261218_144552_766469` 中，两个模型都完成了 22 步，下一步的 DocScope 第 542 号样本触发了越界判决。规则先消去完全匹配的答案，剩余预测和参考答案各一项。Judge 三次给出 `prediction=0, reference=1`，但此时两个索引都只能取 0。训练在更新前停止，没有保存权重。该次运行不能用 `--resume-eval` 恢复，需要重新启动训练。

新请求为两侧剩余项分别编号并用 JSON Schema 枚举合法索引。预检输出 `List Judge OK (step 23 probe)` 表示返回了有效的判决，允许匹配或不匹配。训练仍按一对一匹配计算列表 F1。旧列表缓存只供历史回放使用，无须清空。无法获得合法判决时继续终止更新，失败记录在 `output/docscope_grpo_962/judge-v2/failures/`。

## 两条训练与评测流程

| 模型 | 参数更新 | rollout | 证据页 Reasoner | Agent |
|---|---|---|---|---|
| LoRA-LLM | 0、1，ZeRO-2，r=16，α=32，学习率 1e-5 | 2，TP1 × DP1 | 0 | 1 跑 Locator 和 Extract，2 跑 Reasoner |
| Full-LLM | 3–6，ZeRO-3，CPUAdam，学习率 1e-6 | 与训练共卡 | 3、4 | 5 跑 Locator 和 Extract，6 跑 Reasoner |

- 两组冻结 ViT 和 Aligner。训练集来自 `output/docscope_grpo_962/bm25`，涵盖 962 道独立问题，包括 892 个完整证据输入、869 个 BM25 干扰输入、70 个不可答输入，另有 1 行补齐批次。仅用于训练的 DocScope Dev 和 Test 不再作为独立测试集。
- 两组固定相同输入顺序，沿用 Reasoner v5c、Hybrid Reward v2，输入预算 8192，生成上限 1024，每步 4 题，每题采样 4 次，一轮 458 步，每组生成 7328 个回答。训练奖励与评测打分独立记录。
- 保存第 296、458 步的模型权重。LoRA 保存 Adapter，Full 导出模型到 `/media/data4/leizh/docscope_grpo_962/full_<运行目录名>/`，通过运行目录中的 `trainer` 链接访问。没有优化器状态。第 296 步仅保留用于后续对照。
- LoRA 使用单卡 vLLM，`max_num_seqs=16`。保留双卡梯度更新、每卡 micro batch 1、梯度累积 8 步。单副本承担整批 rollout，实际并发取决于显存和请求长度。训练资源统计按 LoRA 三卡和 Full 四卡计算。
- 各组通过训练验证后立即在各自的 GPU 上并行启动两个评测，只加载第 458 步。LoRA 在 CPU 上合并一次。证据页评测每卡 48 并发，Agent 按 C8192、15 轮、24 并发执行。Locator 和 Extract v3 沿用原始基座。
- 原协议通过 Extract v3 后计算 ACC 和 F1。v1.1 使用原题标签与官方提示，由 cn7 的 Qwen3.5-9B 对抽取前的 Reasoner 答案评分。格式回退采用原始生成文本，未回答及空参考列表计零，列表按元素 F1 计分。Judge 均分允许部分得分。两组训练结束后按任务依次请求 Judge，单任务并发 24，共享缓存。两种评分使用同一份推理结果。
- 证据页沿用 838 道可答题，Agent 沿用 859 道可答题。比较训练前后变化时须保持题集和评分方式一致。v1.1 结果是使用本地 Judge 的重评，保留历史题集和标签。

## 查看进度和恢复

启动时打印的 `RUN` 是本次固定目录。`latest_pair` 链接指向最近一次启动或恢复的目录。

```bash
cd /media/data5/leizh/longdoc/longdoc
run=$(realpath output/docscope_grpo_962/latest_pair)
cat "$run/summary.md"
tail -F "$run/launcher.log" "$run/lora.log" "$run/full.log"
```

用 Ctrl+C 退出 tail 不会停止后台任务。两组训练的逐步日志、资源采样和奖励明细分别在 `$run/lora/D2/` 和 `$run/full_$(basename "$run")/` 的 `train.log`、`resources.jsonl`、`quality.jsonl`、`rewards_v2.jsonl`。训练完成后检查两组各自的 `summary.json`。

- 总表为 `$run/summary.md`，机器可读状态和指标为 `$run/summary.json`。
- 原协议结果在 `$run/eval/<任务>/official.json`，任务为 `lora_gold`、`lora_agent`、`full_gold`、`full_agent`。
- Judge 逐题输出与汇总在 `$run/eval/judge/<任务>/per_question.csv`、`summary.csv`。有缺失判决时会写 `pending.json`，不会把缺失判决当成零分发布。列表计数异常另见 `list_count_warnings.csv`。

同一时间只允许一个配对任务。训练失败不会自动重启，另一组仍能继续。评测进程异常退出后自动重试一次。等原调度进程退出，恢复服务后用下面的命令仅补未完成的评测。它会复核两个保存步数及最终权重，跳过已成功的阶段，复用逐题结果和判决缓存。不要用普通启动命令代替恢复命令，否则会新开一轮训练。

```bash
bash training/docscope_grpo/run_962_pair.sh --resume-eval "$run"
```
