# MMlongBench-Doc 上的 Locator GRPO 评测

在 cn5 的 `/media/data5/leizh/longdoc/longdoc` 目录执行下列命令。评测用
`rl512_s128/trainer/checkpoint-128` 替换旧基线的 Locator，沿用 LoRA-962
Reasoner（D2 的 checkpoint-458）、859 道可答题、原有工具和 65,536 token 的
Locator 上下文。思考预算为 4,096，输出上限为 8,192。

## 在 cn5 上同时启动 Locator 和 Reasoner

先确认 cn7 的 28405 检索和 28785 Judge 转发仍可用。下列命令使用 cn5
GPU 0–3 跑 Locator，GPU 4 跑一份 LoRA-962 Reasoner。每张卡启动一个
vLLM，单卡并发上限 48。四个 Locator 共享本机 18944 端口的 Reasoner。

```bash
bash evaluations/agent/run_locator_rl.sh --check-services --reasoner-gpu 4
bash evaluations/agent/run_locator_rl.sh --nohup --gpus 0 1 2 3 --concurrency 48 --reasoner-gpu 4
out=output/agent/locator_rl512_s128_lora962_c48_cn5r
tail -F "$out/launcher.log" "$out/server4/server.log"
```

`--reasoner-gpu` 使用现成的 LoRA-962 合并权重，校验训练时记录的模型标识。
端口为 `--port` 加 4。指定此选项后不再检查或调用 cn7 的 28522。新目录以
`_cn5r` 结尾，首次运行从头评测全部 859 题，后续使用相同命令可续跑。

切换部署前，如果旧评测仍在运行，请先核对旧目录 `supervisor.pid` 对应的
启动命令。向该主进程发送 `SIGTERM` 后，调度器会清理本轮 worker 和本地
vLLM，保留结果。等旧目录 `run_status.json` 显示 `interrupted` 后再启动。

## 使用 cn7 的外部服务

| cn5 本地端口 | cn7 服务 |
| --- | --- |
| 28405 | MMlongBench-Doc ColEmbed，索引 ID 以 `93564516` 开头 |
| 28522 | 仅使用远程 Reasoner 时需要，服务名 `longdoc-lora458` |
| 28785 | 原版 Qwen3.5-9B，服务名 `p2-extract-v3`，负责答案抽取和 v1.1 复评 |

如果只开了 DocScope 的 28406，请在独立的 cn5 窗口用空闲的 cn7 3090 加载
共享盘上的 MMlongBench-Doc 索引。示例使用 cn7 GPU 7。如果 GPU 7 正在运行
旧检索且已经没有任务依赖它，可先在旧检索窗口按 Ctrl+C，或换另一张空闲卡。

```bash
bash evaluations/agent/start_cn7_colembed.sh 7
```

等到出现 `Ready`，保留各服务和 SSH 转发窗口。在另一个 cn5 窗口执行

```bash
bash evaluations/agent/run_locator_rl.sh --check-services
bash evaluations/agent/run_locator_rl.sh --nohup --gpus 0 1 2 3 --concurrency 48
```

`--check-services` 只读取服务元数据。要完全离线查看四卡分片和命令，使用
`--dry-run`。正式启动前脚本会再次检查服务、端口和 GPU 是否空闲。首次启动
在 CPU 合并 LoRA，需至少 24 GiB 可用磁盘。后续从
`output/locator_grpo/models/rl512_s128` 复用合并结果。

cn5 启动四个单卡 vLLM，端口为 18940 至 18943。每个副本有 48 个 Agent
工作进程，最多同时处理 192 道题。cn7 的服务由所有副本共享，可能排队。
Agent 结束后自动释放本次启动的本地 vLLM，再用 cn7 Judge 复评。

## 进度和结果

```bash
# 使用 cn7 Reasoner 时去掉末尾的 _cn5r
out=output/agent/locator_rl512_s128_lora962_c48_cn5r
tail -F "$out/launcher.log"
# 在另一个窗口查看
cat "$out/progress.json"
cat "$out/comparison.md" "$out/judge_v11/summary.md"
```

中断后用相同命令续跑。已落盘的终态题保留，技术错误也会计入固定分母。
先检查 `summary.json` 中的 `stop_reasons` 和 `scoring_errors`。如果只有复评
中断，重启会跳过本地 Locator 并复用判分缓存。要独立重跑可指定新的
`--output` 目录。

`official.json` 保存 ACC、F1 及权重标识。`comparison.md` 和
`comparison.json` 对照历史 LoRA-962 Agent 的旧 Locator，包含逐题变化、
主动提交率、Page F2 和完整证据覆盖率。证据指标基于 838 道有效标注题。
`judge_v11/result.json` 单独保存 Judge 均分和相对历史基线的百分点变化。

## 在 cn5 补测检索超时的题目

本脚本只针对 `locator_rl512_s128_lora962_c48_cn5r` 的 859 题评测。按原始
Agent 轨迹选择 93 道首搜超时题和 51 道补搜超时题，两个集合没有交集。
每题从头执行完整 Agent，沿用 Locator checkpoint-128、LoRA-962 Reasoner
checkpoint-458、MMlongBench-Doc 的 ColEmbed 索引及原始推理配置。

### 后台等待 GPU 自动启动

在 cn5 上执行一次即可。等待和补测共用同一个 nohup 进程和输出目录锁，
可以退出 SSH。GPU 1 到 5 和全部服务端口需要连续两次检查通过，间隔 30 秒。
每张卡都要没有计算进程，空闲显存大于 47000 MiB，利用率低于 5%。
查询失败或任意一张卡忙都会重新等待。等待期间不占用 GPU。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash evaluations/agent/wait_retry_locator_rl.sh
out=output/agent/locator_rl512_s128_lora962_c48_cn5r_retry144
tail -F "$out/launcher.log"
```

用 `cat "$out/run_status.json"` 查看状态。仅在 `waiting` 期间，
可用 `touch "$out/STOP_WAIT"` 取消等待。取消后如需再次等待，
先移走该标记。标记不会中止已经开始的补测。
用 `bash evaluations/agent/wait_retry_locator_rl.sh --dry-run` 只做离线预检。

### 显卡已空闲时直接启动

已启动后台等待时无须重复执行。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash evaluations/agent/retry_locator_rl.sh --dry-run
# 等 cn5 的 GPU 1 到 5 空闲后执行
bash evaluations/agent/retry_locator_rl.sh --nohup
out=output/agent/locator_rl512_s128_lora962_c48_cn5r_retry144
tail -F "$out/launcher.log"
```

默认 GPU 1、2 各跑一个 Locator，每卡 12 路并发。GPU 3 跑 Reasoner，
GPU 4 跑 ColEmbed，GPU 5 跑答案抽取和 Judge。要换卡可按相同顺序传入
`--gpus 1 2 3 4 5`。所有服务都在 cn5 上，默认端口为 19240、19241、
19244、19245、19246。启动时会检查空闲显卡和端口。首搜按原单查询方式
预计算并缓存，后续检索仍由 Agent 按实际轨迹发起。

从同一个目录用相同命令续跑。默认只对仍有技术故障的题追加一轮，
降至每个 Locator 4 路并发。答错、达到轮次或上下文上限、Reasoner
协议错误都保留。两轮后若仍有故障，先查 `attempt2/technical_failures.json`，
处理后可加 `--attempts 3` 接着跑。全部目标都有无技术故障的结果后，
按首次有效结果替换，保留其余 715 题，复用相同请求的判分缓存。

```bash
cat "$out/run_status.json" "$out/attempt1/progress.json"
cat "$out/corrected/before_after.json"
cat "$out/corrected/comparison.md" "$out/corrected/judge_v11/summary.md"
```

`before_after.json` 比较补测前后的 859 题 ACC、F1 和 Judge。
`comparison.md` 对照历史未训练 Locator 的 LoRA-962 基线。
`corrected/repair.json` 记录逐题替换来源。合并报告链接到原评测和补测
目录中的轨迹，请保留这些目录。
