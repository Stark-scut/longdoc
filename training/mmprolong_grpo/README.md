# MMProLong Reasoner GRPO

[初筛结果与限制](../../docs/MMProLong_REWARD_V3_FIRST_PASS.md) · [详细设计](../../docs/MMProLong_STRUCTURE_AND_REWARD_V3.md)

## 7,468 道原生不可答题的六卡 rollout

在 cn5 由用户执行。使用 GPU 0–5，沿用每卡 16 个请求、每题 8 次和每卡最多 128 条序列。六卡连续空闲 5 分钟后自动启动。只使用原标注 `related_context_pages` 的整页图，模型请求不含答案和标签。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.remaining_rollout start --batch u --watch
```

每个操作都要带 `--batch u`，省略时会选中已完成的 T1 批次。按 Ctrl+C 退出查看，后台任务继续。重新执行原命令可以查看进度或断点续跑。只想取消等待时使用 `stop-wait --batch u`。结果单独保存在 `output/mmprolong_grpo/unanswerable7468_image_v1/rollouts.jsonl`，共 59,744 条，保留 `variant=U` 和 `answerable=false`。

## 剩余 28,269 道可答题的六卡 rollout

在 cn5 上执行以下命令。第一条 Python 命令创建后台任务，打印 PID 和日志路径。第二条只查看等待状态、完成进度、吞吐量与预计剩余时间，按 Ctrl+C 退出查看后后台继续运行。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.remaining_rollout start
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.remaining_rollout watch
```

- 每 60 秒检查 GPU 0–5。六卡均无计算进程、空闲显存至少 95%、利用率低于 5%，且本机端口 25360–25365 可用，连续满足 5 分钟才尝试启动。查询失败、设备变化或启动前加锁复查失败都会重新计时。只管理本次创建的服务进程。其他调度器和用户仍可在最后一次检查后占用 GPU。
- 六个独立 Qwen3.5-9B BF16 副本。每卡同时提交最多 16 题，每题一次请求生成 8 条，vLLM 每卡最多 128 条序列。沿用前两批的原图、提示词和采样配置。本次仅做 rollout。
- 规则初筛后训练集有 33,531 道合格 T1 可答题。按题号排除已跑的 5,000 题，以及测速和预热中已完整生成 8 条的 262 题。保留同一文档的其他题，按题型、页数和输入长度均衡分配。后续若统计全量 Judge，需另行合入 262 题的历史输出，按题号只选一组 8 条。两次测速的目录和取用阶段见 `inputs/summary.json` 的 `timing_runs`，每次还包含 `warmup.jsonl`。
- 本批位于 `output/mmprolong_grpo/remaining_image_v1/`。清单为 `inputs/remaining.jsonl`。每题校验 8 条后存入 `questions/`。全部完成后导出 `rollouts.jsonl` 共 226,152 条，并写入 `DONE`。最新日志由 `latest.json` 指向的 `run_*/runner.log` 和 `gpu*.log` 提供。
- 重复执行 `start` 有单实例锁保护，中断后可用同一命令续跑。若端口长期被占用，可在等待期间执行 `stop-wait`，等取消生效，再以 `start --port-base 25460` 改用连续六个端口。取消等待不会终止已启动的推理进程。

```bash
# 仅查看一次
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.remaining_rollout status
# 仅在需要取消等待时单独执行
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.remaining_rollout stop-wait
```

## 28,269 题的本地 Judge

在 cn5 选两张空闲 A6000，由用户执行。下面示例使用 GPU 0、1，每卡并发 128。只对 `remaining_image_v1` 已生成的回答补充语义判分。输出目录为 `output/mmprolong_grpo/judge28269_image_v1/`，不含前 5,000 题和测速题。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.judge_batch start --batch remaining --gpus 0,1 --port-base 25460 --concurrency-per-gpu 128 --watch
```

用 `judge_batch status --batch remaining` 查看状态，完成后取 `run_*/report/summary.json` 中的 `content.kept` 和 `content_candidates.jsonl`。中断后可重跑同一命令复用已完成的判分。省略 `--batch remaining` 会选中旧的 5,000 题。

## 前两批共 5,000 道纯图像题的本地 Judge

在 cn5 由用户执行。先校验 1,000 题和 4,000 题的原始记录、参考、槽位与去重请求，再在两张空闲 A6000 上各启动一个临时 Qwen3.5-9B 纯文本副本。本命令只访问本机回环地址，使用独立的 v3 缓存。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.judge_batch start \
  --gpus 6,7 --port-base 25266 --concurrency-per-gpu 128 --watch
```

首批 50 个请求用于检查返回格式，判定写入正式缓存。之后每卡最多同时处理 128 个请求。后台运行，Ctrl+C 退出查看。重复执行同一命令可查看运行中的任务或恢复失败的批次。仅查看时可用 `judge_batch status` 或 `judge_batch watch`，离线核验用 `judge_batch check`。

结果目录为 `output/mmprolong_grpo/judge5000_image_v1/`。程序关闭自建副本后从缓存回放，打印 `run_*/report/summary.md` 路径。严格评分保留原始协议，内容评分只对格式错误的回答尝试提取唯一合法的末尾 JSON。两者共享语义判断，分别输出逐条评分、逐题分类和候选清单。仍有未决判断时不写 DONE，重跑时跳过已成功缓存的判定。

## 规则初筛与 CPU 复现

本目录的解析、评分、Judge、插件、测试和输出都与 DocScope 分离。以下命令在 longdoc 仓库根目录运行，使用本地数据与 tokenizer，仅读取原始数据。脚本要求新的输出目录，重复执行时更换 RUN。

```bash
cd /media/data5/leizh/longdoc/longdoc
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MMPROLONG_JUDGE_ONLINE=0
PY=../.venv_grpo/bin/python
RUN=output/mmprolong_grpo/rule_v3_replay_$(date +%Y%m%d_%H%M%S)

"$PY" -B -m unittest discover -s training/mmprolong_grpo/tests -p 'test_*.py'
"$PY" -B -m training.mmprolong_grpo.tests.swift_cpu
"$PY" -B -m training.mmprolong_grpo.structure.measure --out "$RUN/measure"
"$PY" -B -m training.mmprolong_grpo.structure.prescreen --measure "$RUN/measure" --out "$RUN/release"
"$PY" -B -m training.mmprolong_grpo.screen.verify --out "$RUN/release"
"$PY" -B -m training.mmprolong_grpo.screen.review --root "$RUN/release" --out "$RUN/distributed_review"
```

只核验本次交付可执行以下命令。

```bash
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.screen.verify --out output/mmprolong_grpo/rule_v3_20261221/release
```

## 得分和分组

- `structure.answers.build_reference(row, audit={})` 读取原始标注，返回结构化参考。含混时抛出带复核原因的 ValueError。首筛清单同时带原始标签和评分信息，禁止直接喂给策略。
- `reward_v3.scoring.score(completion, reference, finish_reason="stop")` 只接收原始 v5c JSON 字符串。实际调用必须传真实终止原因。合规内容按单值正确性或一对一 F1 计分。协议错误和截断记 −0.1，标量被正确单元素数组包裹时内容分乘 0.9。未知引擎状态和不可决的文本比较返回空奖励，训练入口遇到空奖励会在更新前报错。
- 默认 Judge 离线。重放可以传 `Judge(cache=...)`，只读相同配置的 `judge-v3/` 缓存。仅显式调用 `Judge.from_env()` 并设置 `MMPROLONG_JUDGE_ONLINE=1`、`MMPROLONG_JUDGE_URL`、`MMPROLONG_JUDGE_CACHE` 才启用远程请求。实际部署由用户执行，需设置并核对 `MMPROLONG_JUDGE_MODEL` 和标识冻结权重的 `MMPROLONG_JUDGE_VERSION`。
- `screen.groups.classify(rows)` 接收同一输入的 8 条得分，额外要求 `run_id, variant_uid, sampling_sha, draw_id`，槽位为 0–7。默认可答题至少有两个合规内容分且分差大于 1e−6。U 要同时有合规拒答和强答。缺槽或未决会挂起，重复槽和版本冲突会报错。T1/T2 分开筛选。
- `plugin_v3.py` 只注册 `mmprolong_hybrid_v3`。后续训练行仅含 messages、images、solution。用 `trainer.solution` 绑定版本、问题、参考、变体、页号和最终输入哈希。显式指定 `MMPROLONG_REPORT` 到独立的 `mmprolong_grpo` 运行目录。参考和评分配置变化后重建信封。已验证单进程 CPU 适配和模拟多进程故障，实际多卡、真实 Judge 和 OCR 输入仍待实测。
