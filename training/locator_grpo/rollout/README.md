# DocScope 全量 Agent 轨迹采样

在 cn5 用原始 Qwen3.5-9B 做 Locator 和 Reasoner。脚本只生成轨迹，评分必须单独调用。训练、权重合并和索引构建都不会启动。

## 一次启动

在项目根目录运行。需要 8 张空闲 A6000，默认使用物理卡 0～7。

~~~bash
cd /media/data5/leizh/longdoc/longdoc
bash training/locator_grpo/rollout/run.sh --nohup
~~~

默认输出目录为 `output/locator_grpo/docscope_base_x8`。重复执行同一命令会校验已有结果并续跑。若全部成功落盘，只重新验证和合并。命令中的 `rollout/run.sh` 与上一级目录中用于 GRPO 的 `rollout.sh` 是两个入口。

想指定参数时，可用下面这条等价命令。两条启动命令选一条即可。

~~~bash
bash training/locator_grpo/rollout/run.sh --nohup \
    --gpus 0 1 2 3 4 5 6 --search-gpu 7 \
    --rollouts 8 --concurrency 48 --port 19080 \
    --batch-size 8 --cache-gib 12 --wait-ms 20 \
    --output output/locator_grpo/docscope_base_x8
~~~

- GPU 0～6 每卡一个 TP=1 的 vLLM，端口 19080～19086。单卡共享一份 `/media/data5/leizh/models/Qwen3.5-9B`，同条轨迹全程使用同一副本。
- GPU 7 在 19087 提供本机 NVIDIA ColEmbed。复用 `output/docscope_grpo_598/cn7/index/32171988…` 的完整 273 份 PDF 索引。路径中的 `cn7` 是共享目录名，启动器全部在 cn5 本机工作。
- 使用项目已有的 `../.venv_grpo`，禁用在线下载。启动时沿用 Agent 的空闲卡检查，每张卡应无计算进程、可用显存超过 47,000 MiB 且利用率低于 5%。如端口被占用，可追加 `--port 19180` 改用另一组 8 个连续端口。
- 会在 vLLM 启动期间并行加载 OCR、检查页面文件、生成首搜结果。模型和首搜全部就绪后才开始采样。每卡最多 48 条活跃轨迹，两角色共享并发。第 1 分钟上限为 12，第 2 分钟为 24，此后为 48。完成一条就补充一条。各副本共用按 PDF 聚集的待处理队列，无须等待同题八条同时完成。
- 服务总是由本次启动器创建和清理。默认 `nohup` 命令会打印后台 PID 和日志路径。也可将 `--nohup` 换成 `--foreground` 前台运行。

## 查看状态和中断恢复

~~~bash
cd /media/data5/leizh/longdoc/longdoc
OUT=output/locator_grpo/docscope_base_x8
tail -f "$OUT/launcher.log"
~~~

启动期可单独查看首搜缓存和 vLLM 的加载情况。退出 `tail -f` 不会中断后台采样。

~~~bash
tail -n 30 "$OUT/servers/colembed.log"
tail -n 30 "$OUT/servers/agent0.log"
bash training/locator_grpo/rollout/run.sh --status --output "$OUT"
~~~

运行中约每 20 秒更新 `progress.json`，并追加 `progress.jsonl`。重点看以下字段。

| 字段 | 含义 |
| --- | --- |
| `saved`、`pending`、`questions_complete` | 已接收轨迹、待完成轨迹、集齐所有采样的问题数 |
| `active`、`saved_by_gpu` | 各物理卡活跃数和已保存数，活跃数包含等待工具的 Agent |
| `trajectories_per_hour`、`eta_minutes` | 本次启动进入采样后的平均吞吐和剩余时间，尚无完成样本时 ETA 为空 |
| `cumulative_seconds` | 所有已保存轨迹累计的模型请求和检索耗时，并发期间会重叠 |
| `retrieval` | 首搜缓存命中、动态请求、批大小、队列、向量缓存及 P95 等数据。P95 统计最近最多 512 个观测 |
| `stop_reasons`、`technical_attempts_this_run` | 已接收结果的终止原因、本次启动的技术失败次数 |

如需停止，先核对 `supervisor.pid` 对应的进程仍是本目录的采样启动器，再向该 PID 发送 SIGTERM。启动器会清理本次创建的服务进程组。

~~~bash
pid=$(cat "$OUT/supervisor.pid")
ps -p "$pid" -o pid,etime,args
~~~

确认进程和输出目录后再执行停止命令。

~~~bash
kill -TERM "$pid"
~~~

恢复时沿用原输出目录和生成配置。可更换卡号、起始端口、并发或 `--retries`。显存紧张时可降低至 `--concurrency 24`。更改采样次数、检索配置、模型、提示、题目或生成代码时使用新输出目录。输出目录有单写入锁，已有正式记录校验失败时会停止，避免覆盖原始证据。

检索出错（含首搜）、网络故障等尝试记录在 `failures/`。默认每个任务在本次启动内最多额外补跑一次，重新使用相同种子，第一次无技术故障的结果立即落盘。连续 16 次技术故障会停止并保留已完成记录。已有子服务退出也会停止。轨迹达到最大轮数、上下文或图片上限、输出截断、Reasoner 协议错误等保留为模型行为，不能用重试筛选更好的答案。

## 采样及输出口径

全量使用 `../aaai_commit/DocScope/benchmark.json`，包含 1,046 道可答题和 78 道不可答题，无训练和验证划分。每题按原始顺序号和 0～7 采样编号生成独立轨迹，目标共 8,992 条。采样清单只含 `index`、`qid`、`doc_id`、`question`。参考答案、可答性和金标页只在独立评分时读取。

沿用原生 Agent 的 C8192 控制器、Locator V2 和 Reasoner V5c。最多 15 轮，每次最多读 3 页。各轨迹独立维护历史、工具状态和只追加的 Evidence Memory。Locator 温度 0.8、top-p 1、禁用 top-k，思考预算 4,096，基础种子为 `42 + 1000 × index + 20 × rollout_id`，每次新的 Locator 调用递增 1。Reasoner 关闭 thinking，贪心解码。两角色的上下文上限为 65,536，每次输出上限 8,192。固定请求种子不保证 GPU 批调度变化后的逐字一致。

每道题保存一份首次 Top-10 页码和分数，八次首搜都经原生工具读取缓存。启动时会用少量问题额外比较单查询与同 PDF 批量查询。只要 Top-10 顺序或 Agent 可见的五位小数分数不一致，就退回单条查询。批处理实际大小见 `initial.json` 的 `effective_batch_size`。后续补搜按 PDF 和实际查询执行，仅在完全相同的请求可复用时共享排名，独立构造每条轨迹的观察。首搜准备每 16 个 PDF 保存一次部分结果。

| 文件 | 内容 |
| --- | --- |
| `manifest.json`、`questions.jsonl` | 固定生成参数、本地数据与模型标识、题目清单 |
| `initial.json` | 绑定索引和题目内容的首搜排名 |
| `runtime.json`、`run_status.json` | 启动指令、服务 PID、当前阶段和错误 |
| `traces/<index>-<rollout_id>/<attempt>.jsonl` | 请求、原始响应、每轮图片数、用量、结束原因、工具参数、检索排名、读存页、每次提交和最终状态 |
| `assets/` | 图片引用、文件路径和摘要，回放依赖原始页面和裁剪图 |
| `results/` | 逐轨迹原子写入的有效记录，含原始回答及日志摘要 |
| `summary.json`、`merged.jsonl` | 所有条目校验通过后按问题序号和采样编号合并。以 `complete=true` 判定采样已齐 |

`over_grpo_budget` 用原生 Agent 请求估算此前 Locator GRPO 的预算，指 Locator 单轮输入加预留 1,024 超过 32,768、输出超过 1,024 或图片超过 32 张等情况。两种模板的 token 数可能不同，筛题前仍应按训练模板复算。当前回答模型为原始 Qwen3.5-9B，后续换回 LoRA-962 时需分开看答案差异和页面差异。

## 独立校验与评分

以下命令在采样结束后运行。前两条只用 CPU。`--verify` 核对全部题号、采样次数、首搜、种子、记录与轨迹摘要及合并结果。`--score` 默认用 Hybrid v2 规则并将需要 Judge 的答案分保留为空。

~~~bash
cd /media/data5/leizh/longdoc/longdoc
OUT=output/locator_grpo/docscope_base_x8
bash training/locator_grpo/rollout/run.sh --verify --output "$OUT"
bash training/locator_grpo/rollout/run.sh --score --output "$OUT"
~~~

有可用的 `p2-extract-v3` 服务后，显式传入其 OpenAI 兼容地址执行完整判分。下面使用之前项目的本地转发端口示例。此命令只调用已有 Judge，会缓存相同的语义判断。

~~~bash
bash training/locator_grpo/rollout/run.sh --score --output "$OUT" \
    --judge-url http://127.0.0.1:28785/v1 --concurrency 16
~~~

规则结果在 `analysis/rules/`，完整判分在 `analysis/judged/`。每个目录保存 `scores.jsonl`、`groups.jsonl` 和 `summary.json`。

- `initial/search/read/store/submitted/policy` 依次对应首搜、全部搜索并集、已读、最终记忆、最后一次提交和最后一次由 Locator 主动提交。1,045 道带页标的可答题参与页面指标，其他题保留空值。
- `final_answer_score` 仅统计实际给出的最终答案。未完成任务不会被当成已答题。汇总均分只覆盖已评分答案。最后一次明确的证据不足判断可在 `last_submission_score` 查看。尚待判分的答案单列。
- `joint_v1` 复用旧的主动提交奖励，答案分和同一次提交页的 F2 各占一半。没有主动提交时计零，单靠控制器代交也计零。缺失页标或主动答案待判时留空。
- `variable_joint_groups` 和 `nonzero_advantages` 分别统计奖励有差异的完整组和偏离本组均值超过 1e-8 的轨迹数。它们是离线组内统计，实际 GRPO 仍需按当时的策略重新采样。`core` 指主动答案分或主动提交页召回发生变化。`p_core4` 统计从当前组中无放回取 4 条时观察到核心差异的组合比例。八采样同时报告前四条、后四条及两半都有差异的组数。

## CPU 自检

~~~bash
bash training/locator_grpo/rollout/run.sh --dry-run
bash training/locator_grpo/rollout/run.sh --cpu-test
~~~

第一条只检查本地数据、模型文件元信息、索引头和启动配置。第二条用临时目录和模拟请求测试调度、缓存、重试、图像、轨迹隔离、离线判分和恢复。两条命令均不查 GPU、不连接服务。
