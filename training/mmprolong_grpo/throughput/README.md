# MMProLong 纯图像吞吐测试

在 cn5 用本机两张 RTX A6000 运行 Qwen3.5-9B 基座。已经准备 [测速题](../../../output/mmprolong_grpo/throughput_image_v1/inputs/workloads.json) 与独立的 [1,000 道正式题](../../../output/mmprolong_grpo/throughput_image_v1/inputs/pilot1000.jsonl)。下面的测试只运行测速题，无 OCR、裁剪图、Judge、早停或训练。

## 继续生成 4,000 道新题

已冻结[新增清单](../../../output/mmprolong_grpo/pilot4000_image_v1/inputs/summary.json)，排除首批 1,000 题、两次预热和测速涉及的文档组。每个新文档组取一道可答 T1 题。两卡各 2,000 题，每题完整生成 8 个回答。输入仍为原始证据页。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.rollout start \
  --batch 4000 --gpus 6,7 --port-base 25166 \
  --max-num-seqs 128 --inflight-per-gpu 16
```

后台运行。中断后执行相同启动命令可继续。查看进度用 `../.venv_grpo/bin/python -B -m training.mmprolong_grpo.rollout watch --batch 4000`。完成后 `output/mmprolong_grpo/pilot4000_image_v1/rollouts.jsonl` 只包含新增的 32,000 条回答。首批结果保留在 `pilot1000_image_v1`。两批均可把启动命令中的 `start` 换成 `check` 进行本地 CPU 核验。

## 查看首批 1,000 题进度

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.rollout watch
```

每 3 秒读取本地文件，兼容已经启动的任务。按 Ctrl+C 退出查看。单次查看用 `rollout status`。已完成题数取自按题保存的检查点。ETA 按本轮各卡已完成题数估计剩余时间，取较慢一侧，断点前的题不计入本轮速度。最后几道长回答、服务释放和文件导出可能额外花时间，以 DONE 为准。

## 固定 vLLM 上限，测试客户端在途题数

等两张卡都空闲后由用户执行。每卡用相同的 128 道测速题，三档各完成 2,048 条回答，另有 32 条预热。每档都沿用相同的题目、采样种子、卡号和顺序。测试题与正式题按题目、文档和组隔离。输出使用独立目录，原测速结果和正式检查点保留。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.throughput start \
  --root output/mmprolong_grpo/throughput_queue_v1 \
  --gpus 6,7 --port-base 25166 \
  --max-num-seqs 128 --inflight-per-gpu 16,24,32
```

查看最近一次测试的进度或结果用 `../.venv_grpo/bin/python -B -m training.mmprolong_grpo.throughput status --root output/mmprolong_grpo/throughput_queue_v1`。日志中的 ETA 是当前档的剩余时间。运行结束查看 `summary.md`。

- `--max-num-seqs` 控制每个 vLLM 副本同时调度的序列上限。`--inflight-per-gpu` 控制每卡最多同时等待多少道题返回。测速入口接受逗号分隔的多档值，正式 `rollout start` 接受单值，缺省为上限除以 8。参数在任务启动时生效。
- 每题发送一次非流式请求，8 个回答全部返回才会补题。日志中的 `c128/c192/c256` 代表客户端在途题数乘以 8，该实验三档的服务端上限均为 128。超额的序列可以排队。
- 先比较整档及中段的回答数/分钟、输出 tokens/s、截断和抢占。当前三档的中段速度分别对每卡第 32 到第 96 题完成之间的耗时计速，再相加。平均 Running、Waiting 和 KV 峰值覆盖整个计时阶段，含收尾。若排队增加而吞吐持平，优先较小窗口。若 32 题仍能提速且无抢占，可固定 32 题单独提高服务端上限，再扩大客户端窗口。
- 如需在新目录复现清单，先将上面命令的 `start` 换成 `prepare`，加 `--per-gpu 128` 并改用空目录。现有清单已准备好。检查已生成的清单可将 `start` 换成 `check`。

## 由用户启动

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -u -m training.mmprolong_grpo.throughput start --gpus 6,7 --port-base 25166
```

命令先检查选定的两张卡、显存、计算进程和端口。通过后自动在后台运行，打印 PID、跟踪日志命令和报告路径。启动过程中再检查一次。遇到占用会退出，不会挂起等待或停止原服务。每个副本仅绑定本机回环地址。若需选择不同卡，显式修改 `--gpus`。只给一个卡号时仅运行第一份 48 题，无法衡量双卡总吞吐。

查看最近一次运行进度或结果可执行以下命令。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B -m training.mmprolong_grpo.throughput status
```

[输出根目录](../../../output/mmprolong_grpo/throughput_image_v1/) 下每次启动新建独立运行目录，`latest.txt` 给出最近一次的目录名。每次检查 `runner.log`、`gpu6.log` 和 `gpu7.log`。正常退出后有 `DONE`、`summary.md` 和 `summary.json`，出错检查 `FAILED` 及已有各档日志。仅清理当前脚本创建的进程组。若需要手动中断，确认本次运行 PID 与命令后向调度进程发送 SIGTERM。

## 对照条件

- 每卡独立 TP=1、BF16、显存比例 0.90、模型总长度 8,192、调度步预算 4,096 tokens、eager、chunked prefill、prefix caching 和 Mamba align。服务端序列上限固定 96，三档只调整客户端的在途请求数。这样可以用同一实例比较负载，不能用于比较不同服务端上限的初始化显存。
- 每卡先用两题预热，再固定 48 题，每题一次 `n=8`，不提前终止。每档两卡合计 768 条，三档共 2,304 条，另有 32 条预热。每卡 6、8、12 题在途分别对应最多 48、64、96 条生成序列。部分回答先结束后实际活跃序列数会下降。
- 每卡 22 道单页、23 道两页、2 道三页和 1 道四页，每档保持相同顺序、页面和种子。每个阶段使用独立的 `cache_salt`，关闭多模态预处理缓存，避免后续档位直接复用前一档的图片处理结果。采样 temperature 0.8、top_p 1、top_k 0、关闭 thinking、最多生成 1,024 tokens。
- 使用原始 WebP 页图。视觉处理器像素范围 4,096–1,048,576。v5c 只在本模块内调整为纯图像说明。每题预留 8 个子种子，返回的索引必须覆盖 0–7。HTTP 异常、引擎中止、缺槽会终止本次测试，没有静默重试。到长度上限的回答单独计数。
- 汇总每档端到端回答数/分钟、输出 tokens/s、相对 48 的速度、两卡各自的 P95 请求延迟、运行与等待峰值、KV 缓存峰值和抢占。三档均完成且监控可用时，在零抢占档位中选达到最快速度 95% 的最低并发。观察是否有截断率、输出长度或两卡负载的显著偏差，再决定正式参数。
- 用 `check` 可离线验证已有输入。重新抽取时用 `prepare --root 新目录`，之后运行也要传相同的 `--root`。当前目录已有冻结清单，不需要重建。
