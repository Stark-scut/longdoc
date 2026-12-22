# 实验 B　用 MMLongBench v1.1 的 Judge 重评 838 道标注证据题

保持原问题、标签、证据和已生成的回答，只替换评分流程。这个结果衡量最终答案与参考的语义一致性。它使用本地 Qwen3.5-9B 和历史 838 题，不能直接与 EdinburghNLP 发布的整个 MMLongBench 子集横比。

## 评分方法

[实验脚本](../../evaluations/direct_qa/judge_mmlongbench_v11.py)直接读取本地 `../papers/MMLongBench/utils_prompt.py` 的普通题和列表题两套提示词，包括例子和当前题模板。核对过的上游提交为 `4e415ee`。[v1.1 说明](https://github.com/EdinburghNLP/MMLongBench#v11-update)和[评分实现](https://github.com/EdinburghNLP/MMLongBench/blob/main/utils.py)可供查阅。

1. 用原始题号核对所有模型的题目、文档、标注答案、标注类型、证据页及输入元数据。保留 289 道 Int、159 道 Float、241 道 Str 和 149 道 List。
2. 对正常输出取 `last_reasoner_result.answer`。不走 Extract v3，不用旧的 `pred`，不附加正常回答的 analysis。格式异常时沿用原协议的原文回退，共 109 条，单独标记。数据表中的模型名称不会发送给 Judge。
3. 根据原始 GT 类型选择评分提示。Judge 只看到问题、参考答案和模型的回答，不读取 PDF。普通题给 0 或 1。列表题由模型识别预测项数和覆盖项数，客户端计算 `2 × 覆盖项数 / (预测项数 + 参考项数)`。报告主指标为所有题的得分平均值乘 100。列表的元素 F1 和历史的整套问答 F1 是不同指标。
4. 保留历史题型。安全解析 Python 风格的列表后重新序列化为 JSON。第 682、1057 题的 GT 标为 List 而实际为数字，按单元素列表表示。第 73 题参考是空列表，按上游覆盖项数为零的分支固定计 0，单独标记。其余 Str 标签保持原样。没有引入外部 961 题版本。
5. 仅评可答题。明确 insufficient 计 0。Hybrid-LoRA-94 第 39 题的历史 Reasoner 超时无答案，计 0。P4 第 952 题有原始回答，旧抽取阶段报错，这次可以正常提交。Judge 本身超时、输出截断、分数冲突或计数无法计算时最多尝试三次，未解决时保留错误并暂停出总表，不静默计 0。
6. 如果覆盖数超过预测数或参考数，保留 Judge 的原始计数，按 v1.1 对计算出的 F1 封顶为 1。记录在 `list_count_warnings.csv` 供复核。覆盖数为正但预测数为零时仍会拒绝该结果，避免除零。

## 本次恢复与核对

12 月 18 日的原运行在 2,994 / 2,999 停止汇总。初版客户端的额外计数校验拒绝了 5 个已完整返回的列表评分。使用缓存按上游计算规则离线重建，原错误记录保存在 `recovered_errors/`。逐个比对 2,999 个请求的上游评分函数和所有 9,218 条报告记录，分数一致。第 22、59、409 题共影响 9 条记录。按相同题号从所有模型中一同剔除这 3 题后，11 组均分的排名不变。

[全量结果](../../output/mmlongbench/judge_v11_qwen35_9b_838/full/summary.md) · [计数异常](../../output/mmlongbench/judge_v11_qwen35_9b_838/full/list_count_warnings.csv) · [恢复日志](../../output/mmlongbench/judge_v11_qwen35_9b_838/full/recover.log)

在仓库根目录只用本地缓存重建报告时运行 `../.venv_grpo/bin/python -B -m evaluations.direct_qa.judge_mmlongbench_v11 --offline`。该选项不连接推理服务。

## 在 cn5 执行

以下命令使用 cn7 一张空闲的 RTX 3090。模型服务用未训练的 Qwen3.5-9B。[已有启动脚本](../../training/docscope_grpo/start_cn7_judge.sh)的 `--extract` 使用 16K 上下文和服务名 `p2-extract-v3`。服务名仅为 vLLM 别名，评分客户端实际发送 MMLongBench v1.1 提示。若已经有这个隧道和服务，跳过启动步骤。

```bash
cd /media/data5/leizh/longdoc/longdoc
tmux new -s mmlb_judge_b 'bash training/docscope_grpo/start_cn7_judge.sh --extract auto'
```

按提示完成 SSH 登录。等 vLLM 就绪，按 Ctrl+B 再按 D 分离会话。可把 auto 换为指定的空闲卡号。回到 cn5 执行小样。

```bash
cd /media/data5/leizh/longdoc/longdoc
out=output/mmlongbench/judge_v11_qwen35_9b_838
../.venv_grpo/bin/python -B -u -m evaluations.direct_qa.judge_mmlongbench_v11 \
  --smoke --concurrency 8
```

小样覆盖 11 组实验各 16 题，按完整的评分请求去重后共需 57 次调用。查看 `smoke/per_question.csv` 中三个例子，检查 Judge 是否能区分答案写法和内容错误。

| 原题号 | 希望验证的行为 |
|---:|---|
| 37 | 两本杂志都已给出，数组和 and 连接的文本应当都认出两项 |
| 714 | Development and Integration 是一个名称，单实体答案应整体匹配 |
| 964 | 要求列出阶段，只有数字 2 不能当成两个正确的名称 |

检查这些行可以执行以下命令。

```bash
../.venv_grpo/bin/python -B - <<'PY'
import csv
with open('output/mmlongbench/judge_v11_qwen35_9b_838/smoke/per_question.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['run'] in {'Base','LoRA-598','Full-598'} and r['id'] in {'37','714','964'}:
            print(r['id'],r['run'],r['candidate'],r['gt'],r['old_score'],'->',r['score'])
PY
```

启动全部实验。小样中已经完成的请求会复用。

```bash
cd /media/data5/leizh/longdoc/longdoc
out=output/mmlongbench/judge_v11_qwen35_9b_838
mkdir -p "$out"
nohup ../.venv_grpo/bin/python -B -u -m evaluations.direct_qa.judge_mmlongbench_v11 \
  --concurrency 8 >> "$out/judge.log" 2>&1 < /dev/null &
echo "PID=$!"
tail -f "$out/judge.log"
```

## 结果与复核

- [全量预检清单](../../output/mmlongbench/judge_v11_qwen35_9b_838/full/plan.json)记录模型别名、采样设置、提示和原始文件指纹。离线核验 11 组，每组 838 题，共 9,218 条记录，2,999 个不同请求。按本地 Qwen 分词器和模板估算，最长输入 9,424 token，预留 1,024 token 输出。普通 4K 服务不足以覆盖长回退样本。
- 全部结果保存在 `output/mmlongbench/judge_v11_qwen35_9b_838/full/`。查看 `summary.md`、`summary.csv` 和 `per_question.csv`。每个请求的原始 Judge 回复在上一级 `cache/<request_id>.json`。缓存键包括模型别名、整条消息和生成参数。更换服务实际权重时，另传 `--output-dir`，避免使用旧缓存。
- 服务中断时重启同一模型，重新运行相同命令即可续跑。如果有未解决的请求，检查 `errors/` 和 `full/pending.json`。旧实验文件不会改写。
- 仅需部分模型可加 `--runs Full-211 Full-211-R2 P2 LoRA-598 Full-598`，自动加入 Base。部分模型和小样的报告放入独立子目录，评分缓存可共享。仅本地预检用 `--prepare-only`。
- 评价训练效果时，在同一列的评分方法下比较各个版本。旧分到新分的差异度量评分协议的影响。小样专门挑选了典型难例，不用于模型排名。后续可对旧新规则分歧、两种规则都给满分和都给零分的样本按题型盲审。重点检查数字量级、漏项、多报、实体边界和顺序。对排名差距较小的模型，建议增加独立人工或异系列模型复核。
