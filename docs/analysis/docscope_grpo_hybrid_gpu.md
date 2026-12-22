# DocScope GRPO 训练卡效率和 Full 重跑

2026-12-16 在 cn5 对比两次正式训练。第一轮有 211 组输入，来自 111 个问题的 T1/T2 状态。第二轮有 376 组输入，来自 264 个不同问题和 112 次重放。每组生成 4 条回答。第二轮 Full 只统计已经完成的 91 步，共 364 组。

| 训练 | 卡数 | 每步输入组 | 监控时刻数 | 平均 GPU 利用率 | 采样值为零的占比 | 每训练卡时输入组 | 每训练卡时组内奖励有差异的组数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 初版 LoRA | 1 | 1 | 1723 | 22.6% | 52.3% | 29.85 | 10.19 |
| Hybrid LoRA | 2 | 4 | 589 | 52.8% | 31.0% | 88.04 | 29.03 |
| 初版 Full | 4 | 1 | 1368 | 34.2% | 39.3% | 8.57 | 2.07 |
| Hybrid Full | 4 | 4 | 867 | 61.4% | 14.7% | 29.01 | 6.06 |

用两轮 `resources.jsonl` 中的瞬时读数做每卡算术平均。根据正式训练的 `plan.json` 和各模型 `logging.jsonl` 的修改时间、Swift 训练时长及最后一步记录估算采样窗口。窗口截止到最后完成的训练步，排除启动、最终导出、故障后等待和另一组独占运行的时段。采样间隔不等，部分查询超时。表内不含 Judge，不能据此推算整机成本。初版日志汇总的 22.23% 和 33.65% 包含了启动、保存和退出时段。

第二轮训练时段内 Judge 卡平均利用率约 0.17%。奖励回调记录了 LoRA 345 秒、Full 841 秒，分别约占训练时长的 4.5% 和 7.4%。这包含规则、缓存、请求和跨进程等待。Full 的 364 组中只有 76 组的奖励有差异，32 个训练步的四组奖励全部各自相同。下一轮可以把每卡时有奖励差异的组数与独立评测准确率一起记录。数据、卡数和奖励规则均有变化，吞吐增益不能全部归因于单个参数。

## 原始记录

- `output/docscope_grpo_pilot/comparisons/pair_20261215_114224_2432637/`
- `output/docscope_grpo_hybrid/pair_20261215_231108/train_b16/`
- `/media/data4/leizh/docscope_grpo_hybrid/pair_20261215_231108/train_b16/full/`

## 重跑 Full

在仓库根目录执行。脚本内部使用 nohup，输出新的日志目录 OUTPUT 和权重目录 FULL。加 `--dry-run` 可只检查计划。原有 Full 在第 91 步后中断，未留下可恢复的模型，从基座重新训练。原始 LoRA 不变。

```bash
cd /media/data5/leizh/longdoc/longdoc
bash training/docscope_grpo/run_hybrid_full.sh \
  --full-gpus 2 3 4 5 --judge-gpu 6 --save-every 20 --port 18765
```

启动器先在独立目录试跑两步，不保存试跑权重，然后正式训练。第 20、40、60、80 步使用 FSDP 分片保存训练状态，最多保留最近两个 checkpoint。第 94 步输出完整模型供评测，计入保留数。每次中间存档预计约 105 GiB，轮换时可能有三个存档同时存在，启动前检查 data4 至少有 350 GiB 空间。日志中的 Reward batches 统计已计算奖励的批次，完成以 `train_b16/summary.json` 的 `full.matched_schedule` 和最终权重检查为准。

如果新任务再次中断，把脚本打印的本地 OUTPUT 路径赋给 `previous`，再执行以下命令。需要至少一个已完成的中间存档。恢复会新建目录并读取上一次保留的训练状态，仅读取截至恢复步的历史记录。vLLM 随机生成结果可能与连续训练不同。

```bash
bash training/docscope_grpo/run_hybrid_full.sh --resume "${previous:?请设置上轮 OUTPUT 路径}" \
  --full-gpus 2 3 4 5 --judge-gpu 6 --save-every 20 --port 18765
```
