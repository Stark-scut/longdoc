# MMProLong 证据页 OCR 交接

请为下面的 `pages.jsonl` 编写支持断点续跑的逐页 OCR 解析脚本，提供启动、进度查看和验收命令。只处理清单内的 **2,769 张原始 WebP**。用户本人执行 GPU 任务、模型或数据下载及远程操作。无需操作 Judge、Locator、训练代码或原始数据集。

## 交接入口

**直接将以下文件作为 OCR 脚本的输入。**

```text
/media/data4/leizh/mmprolong_grpo/ocr_v1/manifests/content1637_v1/pages.jsonl
```

同目录有其余三份文件，项目副本位于 `/media/data5/leizh/longdoc/longdoc/output/mmprolong_grpo/ocr_content1637_v1/`。页面清单的 SHA-256 为 `e0b20fe43acf74e34e2264bdb214e4c6248061752ff99580c93133b02fb073a1`。

| 文件 | 用途 |
|---|---|
| [pages.jsonl](../output/mmprolong_grpo/ocr_content1637_v1/pages.jsonl) | OCR 任务输入，每行一页，含原图绝对路径、尺寸、SHA-256、零基页号及各输出路径。无需扫描整个文档 |
| [questions.jsonl](../output/mmprolong_grpo/ocr_content1637_v1/questions.jsonl) | 1,637 行。按 `qid` 查 `pages` 与同序 `page_keys`，对应页面清单的 `page_key`。只用于核对覆盖率和后续组装 |
| [image_paths.txt](../output/mmprolong_grpo/ocr_content1637_v1/image_paths.txt) | 按页面清单顺序列出原图绝对路径，每行一张 |
| [summary.json](../output/mmprolong_grpo/ocr_content1637_v1/summary.json) | 来源、文件哈希、题型与页数统计。启动前核对 `files` 内的哈希 |

来源为 [5,000 题内容评分入选清单](../output/mmprolong_grpo/judge5000_image_v1/run_20261222_001253_1075951/report/content_candidates.jsonl)。已核对两批输入标识、原始标注的 `evidence_pages`、路径、原图哈希和解码。按文档和页号去重后共 1,637 份文档、2,769 张图。单页、两页、三页、四页题依次为 574、1,008、41、14 道。仅含可答题 T1 证据页。

## 页号与输入

- 从 `image_path` 读取原始 WebP，按原图尺寸解析。若后端无法直接读 WebP，可在内存中解码或用同尺寸无损临时图。不要先缩小为 Reasoner 的 1,024 像素输入图。
- `page_index` 是零基物理页号，范围 0–46。共有 110 张第 0 页。例如 `page000.webp` 对应 0。禁止套用 DocScope 的 `page_num - 1`，也不要把单图后端返回的页号、打印页码或任务行号当成物理页号。
- OCR 仅使用图像。按 `page_key` 关联输出，避免仅按 `page000.webp` 之类的文件名保存。文档 ID 中有点号，完整保留 `document_id`。

## data4 存储约定

根目录为 `/media/data4/leizh/mmprolong_grpo/ocr_v1/`。页面清单已写明每页的绝对目标路径，可供后续扩量复用。原图保留在 `/media/data4/leizh/datasets/MMProLong/`。

```text
pages/<document_id>/pageNNN/
  raw.json             原生解析结果，保留完整布局、表格、公式及坐标
  page.json            标准化页面记录，校验通过后最后原子写入
  crops/               预留的图块目录，按 block_id 命名
runs/<run_id>/
  config.json          解析模型、版本、参数、代码版本、清单哈希
  progress.json        总页数、已完成、跳过、失败、速度及 ETA
  failures.jsonl       page_key、错误和重试次数
  summary.json         逐页验收和整题覆盖率
```

`raw_path`、`page_path`、`crops_dir` 分别对应上面三个页面资源。优先完成 OCR。若本轮只解析页面，可先保留 `crops: {}` 和 `crops_ready: false`，下一步直接按原图与框生成 crop，无需重新识别。

标准化 `page.json` 应保留 `page_key, document_id, page_index, image_path, image_sha256, width, height, model, config_sha256, status, blocks, crops, crops_ready`。

- `blocks` 按阅读顺序排列。每块至少有 `block_id, label, content, bbox`。页内 ID 唯一，文本为空时保留空字符串。保留表格和公式原文。框用原图像素 `[x1, y1, x2, y2]`，若后端缩放或旋转，需反变换并检查边界。
- `crops` 用字符串形式的 block_id 作键，值为相对当前页面目录的路径，如 `"7": "crops/b7.jpg"`。下游加载时解析成 `dict[str, Path]`。DocScope-962 的视觉裁剪针对 image、chart。保留 table 框，若另外裁表，记录策略并在后续组装时区分。
- 建议固定本地模型及配置，记录配置哈希。按页原子写入，跨进程避免重复认领。只跳过原图哈希、配置哈希、原生结果和标准化记录均验证通过的页面。空白页单独标记 `empty` 供复核，失败页进失败清单，不能伪装成已完成的空页。配置变更时隔离版本，避免混用。

## 现有实现与验收

- 可优先参考本机 `/media/data5/leizh/longdoc/paddleocr/batch_paddleocr18.py` 的模型初始化。它按 PDF 处理，需另做逐图输入。已有解释器 `/media/data4/leizh/anaconda3/envs/paddleocr_vl18/bin/python`，本地模型目录 `/media/data5/leizh/models/PaddleOCR/official_models/` 下有 `PP-DocLayoutV4` 和 `PaddleOCR-VL-1.8`。这是可选实现，DocScope-962 历史缓存使用 1.5，实际版本务必记录。
- 块映射可参考 [prepare_gold_paddle18.py](../evaluations/direct_qa/prepare_gold_paddle18.py)。下游按 [Page](../agent/documents.py) 的 `Page(index, image, blocks, crops)` 接口组装。保留完整 OCR，训练输入的图像数量和 token 预算后续再核验。
- 最终逐一核对 2,769 个页面键和输入哈希，报告成功、空页、失败、缺失、重复、与全部证据页就绪的题数。按 `questions.jsonl` 逐题核对，全部通过时应为 1,637 题。不要将未处理页当作无证据页或从多页题中静默删除。
