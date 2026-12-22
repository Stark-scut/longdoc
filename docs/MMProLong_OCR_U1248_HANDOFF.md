# MMProLong 第三批 OCR 交接 · 1,248 道原生不可答题

本批标识为 `u1248_v1`。请适配现有 PaddleOCR-VL-1.8 批处理入口，只对 **2,915 张待处理页**运行 OCR 和 image/chart crop。请提供启动、进度查看、断点续跑和验收命令。GPU 任务由用户本人执行。保留前两批缓存与清单，勿操作 Locator、Judge 或训练任务。

## 唯一派工清单

```text
/media/data4/leizh/mmprolong_grpo/ocr_v1/manifests/u1248_v1/pending_pages.jsonl
```

同目录中的全量清单用于缓存核验与验收。不要拼接这些文件或重复派工。项目副本位于 [ocr_u1248_v1](../output/mmprolong_grpo/ocr_u1248_v1/)。

| 文件 | 数量 | 用途 |
|---|---:|---|
| [question_list.tsv](../output/mmprolong_grpo/ocr_u1248_v1/question_list.tsv) | 1,248 题 | 题号、文档 ID、零基相关页号和原始题干，方便查阅 |
| [questions.jsonl](../output/mmprolong_grpo/ocr_u1248_v1/questions.jsonl) | 1,248 题 | 题目和页面键的映射，用于整题验收 |
| [pages.jsonl](../output/mmprolong_grpo/ocr_u1248_v1/pages.jsonl) | 3,018 页 | 全量去重页面，包含有效缓存 |
| [cached_pages.jsonl](../output/mmprolong_grpo/ocr_u1248_v1/cached_pages.jsonl) | 103 页 | 已通过原图、配置、raw、标准化结果和裁剪图校验 |
| [pending_pages.jsonl](../output/mmprolong_grpo/ocr_u1248_v1/pending_pages.jsonl) | 2,915 页 | 本次需要新增 OCR 的原始 WebP，已排除有效缓存 |
| [ready_questions.jsonl](../output/mmprolong_grpo/ocr_u1248_v1/ready_questions.jsonl) | 31 题 | 生成清单时所有页均已通过校验 |
| [summary.json](../output/mmprolong_grpo/ocr_u1248_v1/summary.json) | 1 份 | 文件哈希、候选来源、OCR 配置指纹与统计 |

## 页面来源与存放

- 以 [strict_priority.jsonl](../output/mmprolong_grpo/judge7468_offline_v1/strict_priority.jsonl) 中全部 1,248 个题号为准。纯图像每题 8 条回答，严格解析下正确拒答和强行作答各至少 2 条，已排除检测到的状态与答案文本冲突。这是预筛结果，未按训练配额二次抽样。
- 本批 `variant=U`，`answerable=false`，`kind=unanswerable`，`pilot_batch=7468`。原始 `evidence_pages` 为空，**使用与 rollout 完全相同的 `related_context_pages`**。题目按 1/2/3/4 页分布为 300/348/374/226。共 1,234 份文档、3,022 次页面引用，4 张页面各被两题使用。按完整 `page_key` 去重，物理页号从 0 开始，最大为 42。
- 已对照原始标注、训练切分、rollout 输入与图片哈希，逐一解码 3,018 张原始 WebP。OCR 只读取 `image_path` 的原尺寸图像。按清单中的 `raw_path`、`page_path`、`crops_dir` 保存，复用 `/media/data4/leizh/mmprolong_grpo/ocr_v1/pages/<document_id>/pageNNN/`。本批日志与失败记录单独写入 `/media/data4/leizh/mmprolong_grpo/ocr_v1/runs/u1248_<run_id>/`。
- 103 张旧页可直接复用。当前 31 题已齐，另有 1,217 题需要补页。与上一批 5 张失败页没有交集，无需合入旧批次的重试或保留题。

## 需要适配的入口与验收

当前 `/media/data5/leizh/longdoc/paddleocr/` 中的 `run_mmprolong_ocr.sh` 只支持 1637 和 8405，默认 1637。请增加独立 U 批次入口，保留旧批次行为。`mmprolong_manifest.py` 中 `_load_core` 固定检查 T1，需按批次校验 U。复用 `_check_mapping`、`_check_stats`，核对 `strict_priority_candidates.jsonl`。`mmprolong_ocr.py` 和 `mmprolong_engine.py` 的增量派工、配置核验、恢复与长连接设置需覆盖新批次。此批没有 reserve，不要直接运行旧启动命令。

核对 `summary.json` 的 `files` 和 `auxiliary_files`，再检查源图及 `cached_page`。续跑只处理待处理清单中仍未成功的页。配置冲突或旧缓存损坏应单列报告，避免覆盖。完成后对全量 `pages.jsonl` 和 `questions.jsonl` 验收，目标为 **3,018 页成功、1,248 题全部相关页就绪**。分开报告空页、失败、缺失、无效、重复和受影响的 qid。即使题目不可答，也需要验收全部上下文页。

| 校验对象 | SHA-256 |
|---|---|
| `summary.json` | `03e2ab83d4ed67dc253bf8650186001f1f761d76b40ac4d85510c89ae70a230a` |
| `pending_pages.jsonl` | `9994550dccdaf62ff43fc99461d66fc67478b3a803fa9401331b9345ac4e1547` |
| `pages.jsonl` | `e88ef38e26305ff259a95080caacaa779253a8deabb7aa99a0dcf17300c59e4a` |
| OCR 配置 | `9442e85c622658b97d43547eba4c87afad7c0c52f0a00cd74dc94c2aa3d23483` |
