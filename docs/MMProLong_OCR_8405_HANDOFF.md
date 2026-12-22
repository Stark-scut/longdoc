# MMProLong 第二批证据页 OCR 交接

请用原尺寸 WebP 解析 `pending_pages.jsonl` 中的 **9,173 个独立页面**。GPU 操作由用户执行。已有页面、原始数据、旧版清单和 Judge 缓存保持不变。

```text
/media/data4/leizh/mmprolong_grpo/ocr_v1/manifests/content8405_v1/pending_pages.jsonl
```

项目副本在 [ocr_content8405_v1](../output/mmprolong_grpo/ocr_content8405_v1/)。本批沿用 [首批存储约定](MMProLong_OCR_1637_HANDOFF.md)，按完整的 `page_key` 去重，页号从 0 开始。结果写入每行指定的 `raw_path`、`page_path` 和 `crops_dir`。原缓存与本批共用 `/media/data4/leizh/mmprolong_grpo/ocr_v1/pages/`。

## 训练候选

沿用前 5,000 题的 Hybrid Reward v3 内容口径。要求 8 条判分齐全，至少两条可比内容分相差超过 1e−6，且奖励有差异。只由格式、截断等引起的奖励差异不算入选。纯图像预筛用于挑选训练候选，训练时再对 OCR + crop 输入核对预算、重新采样及计算 Advantage。

| 来源 | 纯图像题数 | 确认入选 | 待判 |
|---|---:|---:|---:|
| [第一批](../output/mmprolong_grpo/judge5000_image_v1/run_20261222_001253_1075951/report/summary.md) | 5,000 | 1,637 | 0 |
| [第二批离线回放](../output/mmprolong_grpo/judge28269_replay_9140_v1/report/summary.md) | 28,269 | 6,768 | 1 |
| 两批不重复题号合计 | 33,269 | 8,405 | 1 |

候选有 4,888 道 reasoning、2,783 道 single、608 道 multi_local 和 126 道 multi_distributed。共 7,555 份文档，12,169 次页面引用，11,937 张独立页面。另有 262 道测速或预热题未纳入这两批 Judge。两批合并后的 `content_candidates.jsonl` 只包含已确认入选的 8,405 条标识，不含答案。

第二批 Judge 实际完成 9,140 / 9,141 个请求，未生成原任务的 DONE。使用同版本 Judge 缓存在 CPU 上回放，核对全部导出和逐题检查点。唯一待判题为 `plos-10.1371-journal.pmen.0000226_single_001`，第 7 条回答（draw_id 6）有一个配对判定失败。其他回答已出现 0.5 与 1.0 的可比内容得分，任何合法补判都会使该题入选。遵循完整判分要求，暂将其单独列于 `reserve_questions.jsonl` 和 `reserve_pages.jsonl`，没有加入正式清单。原始失败记录、缓存和奖励代码未修改。

## 实际派工和验收

同目录下的文件有交集，**只向 OCR 队列提交一次 `pending_pages.jsonl`**。其余清单用于核对、分批或重试。

| 文件 | 数量 | 用途 |
|---|---:|---|
| `pending_pages.jsonl` | 9,173 | 本轮派工清单，含首次处理的 9,168 页及首批失败的 5 页 |
| `new_pages.jsonl` | 9,168 | 首批从未处理过的新页 |
| `retry_pages.jsonl` | 5 | 首批均因 OCR 区域生成达到长度上限而失败，关联 6 题。可单独调整重试策略并记录参数 |
| `new_batch_pending_pages.jsonl` | 9,169 | 只满足第二批新入选题所需的增量，包含 1 张首批失败页 |
| `pages.jsonl` | 11,937 | 两批全量唯一页，包含已验收通过的 2,764 页 |
| `questions.jsonl` | 8,405 | 两批完整题页映射，用于最终覆盖率验收 |
| `new_questions.jsonl` | 6,768 | 第二批完整题页映射，9,400 次引用对应 9,255 张不同页 |
| `ready_questions.jsonl` | 1,691 | 生成清单时 OCR 和裁剪资源已就绪，首批 1,632 题加第二批 59 题 |

`pending_image_paths.txt` 与待处理页面同序，`image_paths.txt` 与全量页同序。启动前核对 `summary.json` 中的 `files`、`auxiliary_files` 和原图哈希。上一批的配置哈希保存在 `ocr.config_sha256`。

旧工具 `/media/data5/leizh/longdoc/paddleocr/mmprolong_manifest.py` 固定了首批路径、哈希、数量、每文档一题和每页只被引用一次的假设。需为新批次适配读取与运行标识，不能直接运行旧默认命令。按题号和页面键分别保证唯一，允许同一文档多题、同页被多题使用。校验所有题引用的页面键集合等于全量页面键集合。启动时可读取全量清单并用 `cached_page` 验证后跳过成功页，或直接从待处理清单派工并在续跑时复验。完成后以全量清单核对 11,937 页和 8,405 题，逐题要求所有证据页均通过，失败和空页单独报告。
