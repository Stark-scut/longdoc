# cn7 单张 RTX 3090 部署 DocScope Judge

本页是部署与接入方案。仅给出手动命令，尚未连接 cn7 或启动任何服务。当前训练入口仍会自己启动本地 Judge，**下列命令只用于独立验证远程评分链路**。

## 资源与依据

cn5 预留四张 A6000 做 Full-LLM 训练、两张做同步 rollout。其余两张可空出。cn7 用一张空闲 3090 运行冻结的 Qwen3.5-9B Judge。训练、rollout 权重同步、图像和判分缓存都留在 cn5。跨节点消息只含判分提示词、题目、参考答案、候选答案及评分响应，不传 PDF、图片、分析过程或梯度。

- [旧 Agent 的外部服务分支](../../evaluations/agent/run_colembed_reasoner_v2_a100.sh#L33) 在给出 COLEMBED_URL 时先检查服务，然后直接启动 Agent。[服务检查](../../agent/retrieval.py#L63) 还会校验索引 ID。
- 既往 cn7 的 [ColEmbed 日志](../../output/agent/colembed_cn7_gpu4_8092.log) 记录监听 127.0.0.1:8092。[cn5 的 Agent 日志](../../output/agent/a6000_g0g5_tp1_colembed_cn7_locator_v2_final_reasoner_budget4096_c24.log) 记录使用 127.0.0.1:18092。未找到原始转发命令，下面用 SSH 本地端口转发复用这一部署结构。
- [最近完成的 Full 训练](../../output/docscope_grpo_hybrid/full_20261216_161430_29650/train_b16/summary.json) 有 1,504 条生成，其中 466 条命中已有判分、212 条标为 online。按 online 的 key 去重有 112 个，分布在 50/94 步。重复答案可共享同一次判分，重试可能产生额外 HTTP 请求。同期 resources.jsonl 中 GPU 6 峰值 38,999 MiB，1,409 次采样中 19 次利用率大于零，算术平均约 0.89%。稀疏采样可能漏掉短峰值。
- 同次 judge.log 记录模型加载约 16.8 GiB，原实例可用 KV 预算 20.58 GiB。24 GiB 卡上需要收缩缓存。保留 BF16、4096 上下文、原判分协议与重试策略，建议先测最多 8 并发、0.90 显存预算。尚未实测容量或延迟。

## 1. 在 cn7 检查并启动 Judge

在 cn7 的独立终端或 tmux 窗口运行。模型和解释器按历史工作区路径假设，先核对。以下脚本要求手动输入空闲卡号，不预设当前哪张卡可用。使用前台服务，Ctrl+C 即可停止。

```bash
(
  set -euo pipefail
  cd /media/data5/leizh/longdoc
  py="$PWD/.venv_grpo/bin/python"
  model=/media/data5/leizh/models/Qwen3.5-9B
  test -x "$py" && test -r "$model/config.json" || { echo "请核对 cn7 的环境与模型路径"; exit 1; }
  "$py" -B -c 'from importlib.metadata import version; print("vLLM", version("vllm"))'
  nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
  read -rp '输入空闲的 3090 编号 ' gpu
  [[ "$gpu" =~ ^[0-9]+$ ]] || exit 1
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
  export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
  log="$PWD/judge_cn7_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
  echo "$log"
  "$py" -B -u -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name docscope-judge \
    --host 127.0.0.1 --port 18765 --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 4096 --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enforce-eager --seed 42 --enable-chunked-prefill --enable-prefix-caching \
    --mamba-cache-mode align --chat-template-content-format string \
    --default-chat-template-kwargs '{"enable_thinking":false}' 2>&1 | tee "$log"
)
```

如果启动时提示目标显存高于空闲显存，先确认卡上是否有其他计算任务。如果是预填充峰值 OOM，可将 max-num-seqs 降到 4、max-num-batched-tokens 降到 2048，保留分块预填充和 4096 上下文。若报 KV 容量不足，先看剩余 KV 预算，继续降低显存利用率上限可能让情况更差。不要无记录地切换量化权重或截断答案。

## 2. 在 cn5 建立隧道

在 cn5 的独立终端运行并保留连接。主机名按 cn7 可解析假设，需要时换成已核实的 SSH 地址。两个端口均绑定到各自的回环地址。cn5 选 28765，避免与历史本地 Judge 的 18765 和 rollout 的 18766 冲突。

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 -L 127.0.0.1:28765:127.0.0.1:18765 leizh@cn7
```

## 3. 在 cn5 用项目的真实判分协议测试

在另一个 cn5 终端执行。此测试会真实调用 cn7 两次，绕过规则与缓存，分别检查等价和不等价答案，不写训练数据。通过只说明服务和协议可用，不足以证明跨硬件输出完全一致。

```bash
cd /media/data5/leizh/longdoc/longdoc
../.venv_grpo/bin/python -B - <<'PY'
import httpx
from training.docscope_grpo.hybrid_reward import MODEL, TEMPLATE, request
url = "http://127.0.0.1:28765/v1"
with httpx.Client(trust_env=False, timeout=120) as c:
    models = c.get(url + "/models").raise_for_status().json()["data"]
    if MODEL not in {m["id"] for m in models}:
        raise RuntimeError(models)
    for answer, expected in [("four", True), ("five", False)]:
        prompt = TEMPLATE.format(question="What is two plus two?", gold_answer="4", model_answer=answer)
        result = request(c, url, prompt, 512)
        print(answer, result)
        if not result["decision"] or result["decision"]["consistent"] is not expected:
            raise RuntimeError("Judge preflight failed")
PY
```

## 4. 下一阶段的接入边界

1. 给 [hybrid_pair.py](../../training/docscope_grpo/hybrid_pair.py#L351) 增加可选的 --judge-url，与 --judge-gpu 互斥。填写 http://127.0.0.1:28765/v1，没有该参数时保留本地模式。外部模式移除本地 Judge 卡的锁、空卡检查、采样和进程启动，不占用或停止 cn7 的服务和隧道。
2. 保留 [hybrid_reward.py](../../training/docscope_grpo/hybrid_reward.py#L169) 的 DOCSCOPE_JUDGE、模型别名、结构化输出、评分规则、锁及重试。当前启动器第 291、444 行会覆盖外部环境变量，不能仅靠 export 切换。将本地进程 poll 与真实评分探针分开。远程连接失败要在启动前阻断，运行中在统一步边界报告并处理故障，不能让单 rank 单独退出或把网络失败当错误答案。
3. [full_retry.py](../../training/docscope_grpo/full_retry.py#L15) 目前用本地启动命令检查模型。远端模式另记模型版本或文件指纹、模板哈希、服务参数、vLLM 版本和地址，保留旧记录兼容性。缓存键只含 qid 和 prompt，确认模型与模板一致再复用，否则隔离缓存。换机器后用少量真实样本回放核对判定。
4. 后续 Full-LLM 启动器和短测入口共用同一远端配置。旧的手动基准函数仍会启动本地 Judge，不能直接用于本方案。记录远端请求的中位和 P95 延迟、失败重试、每步奖励耗时和隔离组数。资源成本分别列 cn5 的 A6000 卡时与 cn7 的 3090 卡时。
