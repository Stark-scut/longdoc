# cn5 P0 实施记录

北京时间，2026-12-15 起。仓库 `/media/data5/leizh/longdoc/longdoc`，本次输出 `output/cn5_p0_20261215`，简称 O。交接书和已有实验保留原样。

- 00:25–00:31 完整读取交接书。HEAD `863ba13635fd47e69f087807a8e500dd77728307`。原工作树有修改和未跟踪文件，见 O/initial_status.txt 与 O/initial_agent.patch。沙箱内 GPU 与外网不可见，授权主机上 nvidia-smi 看到 0–6 七张 A6000，首次采样均 48577 MiB 空闲、0%、无计算 PID。torch.cuda.is_available=True，设备数 7，CUDA 12.9。torch 2.11.0、ms-swift 4.5.0、vLLM 0.24.0、transformers 5.12.1、PaddleOCR 3.8.0、Paddle GPU 3.2.1。工作盘 /tmp /dev/shm 分别剩余 93/15/189 GiB。主机直连 HF 官方数据集 HEAD、GET 均 200。见 O/preflight.log 与 O/xl_api.json。版本固定为 72954bd70ffffe230f08b57c57fa9274ec14d7ea。
- 00:33 cn5 调度器 PID 1680123 开始采样。主机前台 CUDA 可见性和后台设备分配分开验证。记录在 O/scheduler 下，.queue 请求按白名单调度，.stop 只停自己的任务。一次查询超时后重置连续空闲时间，排除其他人运行中的物理卡。
- 00:37 用户调整任务，暂停 XL-DocBench，不再下载和 OCR。下载 PID 1682500 已收到 STOP 并写出末次汇总，保留原始发布版及中间文件。后续工作只用 DocScope 作为 RL 数据，实验 C 仍按冻结的 MMLongBench-Doc 协议。
- 00:39 已启动 DocScope 旧版 PDF / 页面图 / OCR / crop 映射、哈希及尺寸审计，读取旧 SFT 暴露和候选清单，并对 MMLongBench 的 PDF 和 OCR 做交叉去重。输出 O/data/docscope。

## XL-DocBench 下载排查与补回，2026-12-15 下午

本轮仅按用户后续要求处理 XL-DocBench 下载，保持外部评测集隔离。数据根目录为 `/media/data5/leizh/longdoc/aaai_commit/data/XL-DocBench`。原始发布版、旧 PDF、旧分片、题目及评测协议均保留。基线共 292 份，147 份 PDF 页数和字节数相符，20 份版本不符，125 份缺失。对应上下文齐全的单文档题 620 道、跨文档题 36 道。

- 17:58 小批量实测两份 BIS、两份 OCC 成功。随后启动独立的 83 份候选队列，主机 PID 2804423，两个下载线程，同域名串行。目录为 `reports/recovery/20261215_175833_432848`，包含原汇总、运行参数、逐项记录和进度。任务退出时写入 end.json，检查 counts 中是否有 paused、skipped 或错误。
- 联合国 doc_000002 从 229113856 字节处校验重叠区间并续传成功，HTTP 206，745 页、304621799 字节。doc_000057 从 WHO 公开版本补回。BIS 从原站入口页提取公开 PDF，OCC 使用可连通的官方域名。脚本要求 PDF 签名、pdfinfo、页数及字节数通过，SHA-256 仅用于本地复核。保留 35 GiB 磁盘余量，另有 reports/STOP 暂停标记。共享下载锁避免重复运行。
- 版本核查使用 pdftotext 与每个问题标注页集合比对至少 40 个字符的支持性引文。仅标准化 Unicode、大小写与空白，无法提取或匹配的引文需人工检查。doc_000070 三处引文均落在标注范围外，doc_000321 有五个标注页超出实际页数。原有 20 份不一致版本均不计入评测。版本核查结果见 reports/recovery/audit.json，剩余缺口按单独补回后可新增上下文完整题目数排序，见 reports/recovery/gaps.csv。下载中主汇总每五份刷新一次，逐文档记录更新更快。
- 7 个离线测试通过，包括续传、忽略 Range、断点内容不同、总长度错误、HTML、403 和排除已有或待审文件。未处理授权受限来源，也未改变 DocScope、OCR 和训练任务。

在代码仓库下运行以下命令查看状态和离线复核。

```bash
cd /media/data5/leizh/longdoc/longdoc
X=/media/data5/leizh/longdoc/aaai_commit/data/XL-DocBench
cat "$X/reports/download_summary.json"
tail -20 "$X/reports/recovery/batch_20261215_175833_206635.log"
cat "$X/reports/recovery/20261215_175833_432848/progress.json"
../.venv_grpo/bin/python -B -m training.reasoner_rl.xl_review
../.venv_grpo/bin/python -B -m unittest discover -s tests -p test_xl_recover.py -v
```

只在旧进程退出且磁盘空间充足后重试。先确认无人工设置的 STOP，运行不带参数的 xl_recover 查看候选数，必要时用 --ids 指定仍需重试的编号。以下命令会启动新一轮下载。

```bash
../.venv_grpo/bin/python -B -u -m training.reasoner_rl.xl_recover --apply --detach
```

18:03 阶段核验。166 份页数及字节数相符，20 份版本不符，106 份仍缺少原文。共 186 份本地 PDF 通过已记录的 SHA-256 和大小复查，原有 167 份的记录与补下载前完全一致。单文档题 707 道、跨文档题 44 道上下文齐全。旧版差异核查的 205 条可比较引文中，86 条命中标注页集合，9 条只在其余页命中，110 条未精确命中。后台下载仍在继续，最终数量以更新后的逐项结果和汇总为准。
