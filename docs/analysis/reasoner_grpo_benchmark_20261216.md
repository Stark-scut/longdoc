# Reasoner GRPO 手动基准命令

配套 [审查报告](reasoner_grpo_system_audit_20261216.md)。本页是供讨论和人工执行的命令草案。没有更改项目启动器、Swift、模型或训练脚本。只对文档里的命令做离线校验，未运行任何 GPU 路径。以下各块使用同一个 Bash 终端。所有 GPU 编号是实验分配建议，当前空闲状态未知。**按组串行，先检查计划，再决定是否跑单组。**

## 1. 配置

|组|训练卡|Rollout 卡|训练设置|服务设置|
|---|---|---|---|---|
|F0|0,1,2,3|同卡|FSDP2 CPU，1×4 累积|4 实例，每副本 4|
|F1|0,1,2,3|4,5|同 F0|TP1 DP2，8/副本，全同步|
|F2|0,1,2,3|4,5|关闭 FSDP2 CPU，其余同 F1|同 F1|
|L0|0,1|同卡|DDP，1×8，阶段卸载|2 实例，每副本 8|
|L1|0|4|单卡，1×16，无阶段卸载|TP1 DP1，16，全同步|
|L2|0|4|同 L1|同 L1，启用 Adapter 热加载，最大 rank 16|
|L1b|0,1|4,5|DDP，1×8，无阶段卸载|TP1 DP2，8，全同步|
|L3|0,1|4,5|同 L1b|同 L1b，增量|

第一批建议 F0、F1、F2、L1、L2。另给独立冻结 Judge 卡 6，卡 7 预留。只做多卡 DDP 诊断时再使用 L0/L1b/L3。L1 单进程仍由 torchrun 启动，确认实际 world_size=1。F3 当前缺 DeepSpeed，F4 缺独立 Judge 卡，F5 容量不足或需额外证据，不提供会在本机误启动的命令。

**继承项**　从历史 plan.json 的完整 argv 派生，输出 shell 转义后的最终参数。固定 Qwen3.5-9B、qwen3_5、BF16、flash_attn、thinking=false、split=0、固定题序、seed=data_seed=42、G=4、generation_batch_size=16、num_iterations=1、beta=0、loss_type=grpo、advantage_estimator=grpo、scale_rewards=group、importance_sampling_level=token、epsilon=.2、无额外 rollout IS、temperature=.8、top_p=1、top_k=0、max_length=7168、max_completion_length=1024、truncation_strategy=delete、overlong_filter=false、不掩掉截断回答、不动态采样、不异步。每步固定 4 题。原生默认值由同一安装包展开，运行后以新 args.json 与历史逐项核对。

Full 全部解冻，LR=1e-6，move_model_batches=8，SHARDED_STATE_DICT，FSDP AC，HF 两项 checkpointing=false，sync_each_batch=true、reshard_after_forward=true。LoRA all-linear、rank16、alpha32、dropout0、冻结视觉和 aligner、LR=1e-5、HF gradient_checkpointing=true。两者 AdamW torch fused，β1/β2=0.9/0.95，eps=1e-8，wd=.1，max_grad_norm=1，constant、warmup=0。logging_steps=1，log_completions=true，report_to=none，dataloader_num_workers=0。T/hybrid_pair.environment 保留 OMP=4、IMAGE_MIN/MAX_TOKEN_NUM=4/1024、NCCL_IB_DISABLE=1、NCCL_NET=Socket、VLLM_USE_V2_MODEL_RUNNER=0 和原缓存设定。Judge 完整命令来自历史 judge.json，端口 18765，缓存每组从 A 重新复制，避免先跑的组加热后续组。仅可重用相同请求的判定。

同卡沿用 0.53、TP1、sleep=2；独立服务使用 Swift rollout，127.0.0.1:18766、通信端口 51216，TP1、0.80、同步引擎，训练端 sleep=0。两者均为 8192、12 图、0 视频、min_pixels=4096、max_pixels=1048576、eager=true、prefix=false、MM=0。独立服务与训练端使用相同图像参数。Judge 是 vLLM OpenAI 服务，不能替代带同步接口的 Swift rollout。模型刷新会用额外通信端口，限可信单机环境。原 colocate 的引擎 seed 按 rank 设置，服务端入口固定 seed=42，但 swift/pipelines/infer/rollout.py:649–650 的 worker 调用 get_seed()，改变分发后随机流可能变化，不以逐字一致作为随机基准的条件。

## 2. 人工环境检查

以下包含 GPU 查询，仅供操作者自行执行。本次审查没有运行这些命令。

```bash
cd /media/data5/leizh/longdoc/longdoc
nvidia-smi topo -m
nvidia-smi --query-gpu=index,uuid,name,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,memory.free,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
nvidia-smi nvlink --status
lscpu
command -v numactl && numactl --hardware
df -h /media/data4/leizh /media/data5/leizh /dev/shm
free -h
```

记录 PCIe、NUMA、NVLink 和业务进程。卡号保持不动完成整套比较。同一轮需保留独占可用卡。训练卡 0 是预期同步发送端。需要调查通信时，仅给一轮添加 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,P2P,SHM`，查各 role 日志，主基准去掉调试。机器没有 NVLink 时记录即可。

## 3. 复制一次以下 Bash 函数

此函数只存在于当前终端。格式为 `reasoner_bench 组名 步数 plan或run 单因素`。默认 plan 仅读配置和打印命令，run 由操作者显式选择才会建目录、检查空卡、启动和回收本次进程。短测不写 checkpoint，移除会在最后一步强制导出的回调。`io` 仅用于 Full，12 步时第 6 步写 DCP 并在末步导出。94 步强制 `production` 且恢复原保存策略。不要把基准目录当作断点恢复入口。

**检查范围**　10 个 Bash 代码块通过 bash -n，两个内嵌 Python 片段通过语法检查。使用本地历史 JSON 在仅含标准库的参数构造段检查了下列 41 个计划，核对 G、batch、卡数、CPU offload 和保存回调。未加载 Swift 参数解析器，未验证服务握手、训练、保存或 GPU 运行。

```bash
reasoner_bench() (
  set -euo pipefail
  cd /media/data5/leizh/longdoc/longdoc
  ../.venv_grpo/bin/python -B -u - "$@" <<'PY'
import sys, os, time, signal, contextlib, shlex, hashlib, json, shutil, fcntl
from pathlib import Path
case, ns, action, tweak = (sys.argv[1:] + [""] * 4)[:4]
n = int(ns or 3)
action, tweak = action or "plan", tweak or "base"
if len(sys.argv)>5 or action not in ("plan","run") or not 3 <= n <= 94:
    raise SystemExit("use CASE 3..94 plan|run [variant]")
if case not in ("F0","F1","F2","L0","L1","L2","L1b","L3"):
    raise SystemExit("unsupported case")
full = case.startswith("F")
mode = "full" if full else "lora"
server = case not in ("L0","F0")
lora = case in ("L2","L3")
train_ids = [0,1,2,3] if full else ([0] if case in ("L1","L2") else [0,1])
roll_ids = ([4] if len(train_ids)==1 else [4,5]) if server else []
judge_ids = [6]
if tweak not in ("base","io","production","mb2","mb4","graph","prefix","mm2","mm4",
                 "u85","u90","seq8","seq16","tp2","dp1","dp1seq8"):
    raise SystemExit("unsupported variant")
if (n==94) != (tweak=="production") or (tweak=="io" and (not full or n!=12)):
    raise SystemExit("production requires 94 steps; io requires Full 12")
if not server and tweak not in ("base","io","production","mb2","mb4"):
    raise SystemExit("server only variant")
if tweak=="tp2" and len(roll_ids)!=2:
    raise SystemExit("TP2 requires two rollout GPUs")
if tweak in ("dp1","dp1seq8"):
    roll_ids = [4]
tp = 2 if tweak=="tp2" else 1
dp = len(roll_ids)//tp
mb = int(tweak[-1]) if tweak in ("mb2","mb4") else 1
ga = 16//(len(train_ids)*mb)
assert mb*ga*len(train_ids)==16
seq = 8 if tweak in ("seq8","dp1seq8") else 16 if tweak=="seq16" or dp==1 else 8
ids = train_ids+roll_ids+judge_ids
assert len(ids)==len(set(ids))
root = Path.cwd()
runs = root/"output/docscope_grpo_hybrid"
A = runs/"pair_20261215_231108"
B = runs/"full_20261216_161430_29650"
key = f"{case}_{tweak}_s{n}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
out = runs/"systems_bench"/key
save = tweak in ("production","io")
folder = (Path("/media/data4/leizh/docscope_grpo_hybrid/systems_bench")/key if full and save else out)/mode
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def arg(cmd,k):
    return cmd[cmd.index(k)+1]
def put(cmd,k,val):
    if k in cmd:
        cmd[cmd.index(k)+1] = str(val)
    else:
        cmd.extend([k,str(val)])
def drop(cmd,k):
    if k in cmd:
        i=cmd.index(k)
        del cmd[i:i+2]
def flag(b):
    return str(b).lower()
plan = read((B if full else A)/"train_b16/plan.json")
digest = "537b4401ebf4ee391bf8da1abb638607955a53f8f6b8ba510d15458fa37b3fd8"
assert plan["sha256"]==sha(B/"fixed.jsonl")==sha(A/"fixed.jsonl")==digest
assert sha(A/"fixed.audit.jsonl")==sha(B/"fixed.audit.jsonl")
cmd = plan["commands"][mode].copy()
cmd[0] = sys.executable
cmd[next(i for i,v in enumerate(cmd) if v.startswith("--nproc-per-node="))]=f"--nproc-per-node={len(train_ids)}"
for k,val in dict(dataset=B/"fixed.jsonl", output_dir=folder, max_steps=n,
                  gradient_accumulation_steps=ga, per_device_train_batch_size=mb,
                  generation_batch_size=16, save_strategy="steps" if save else "no").items():
    put(cmd,"--"+k,val)
if not save:
    drop(cmd,"--callbacks")
    drop(cmd,"--save_total_limit")
    put(cmd,"--save_steps",n+1)
if tweak=="io":
    put(cmd,"--save_steps",6)
cfg = read(B/"sharded_fsdp2.json")
if full:
    if case=="F2":
        cfg["fsdp"]="full_shard auto_wrap"
        cfg["fsdp_config"]["cpu_offload"]=False
    put(cmd,"--fsdp",out/"fsdp.json")
judge = read(B/"judge.json")["command"]
judge[0]=sys.executable
jp, rp, gp = 18765,18766,51216
put(judge,"--port",jp)
roll = []
if server:
    engine = json.loads(arg(cmd,"--vllm_engine_kwargs"))
    if tweak=="prefix":
        engine["mamba_cache_mode"]="align"
    roll = [sys.executable,"-B","-u","-m","swift.cli.rollout",
            "--model",arg(cmd,"--model"),"--model_type","qwen3_5",
            "--torch_dtype","bfloat16","--enable_thinking","false","--seed","42",
            "--host","127.0.0.1","--port",str(rp),
            "--vllm_use_async_engine","false","--vllm_tensor_parallel_size",str(tp),
            "--vllm_data_parallel_size",str(dp),"--vllm_max_num_seqs",str(seq),
            "--vllm_max_model_len","8192","--vllm_enable_lora",flag(lora),
            "--vllm_max_lora_rank","16","--vllm_enforce_eager",flag(tweak!="graph"),
            "--vllm_enable_prefix_caching",flag(tweak=="prefix"),
            "--vllm_mm_processor_cache_gb",{"mm2":"2","mm4":"4"}.get(tweak,"0"),
            "--vllm_gpu_memory_utilization",{"u85":"0.85","u90":"0.90"}.get(tweak,"0.80"),
            "--vllm_limit_mm_per_prompt",arg(cmd,"--vllm_limit_mm_per_prompt"),
            "--vllm_engine_kwargs",json.dumps(engine)]
    for k in ("tensor_parallel_size","gpu_memory_utilization","max_model_len","max_num_seqs",
              "enforce_eager","limit_mm_per_prompt","mm_processor_cache_gb","engine_kwargs",
              "enable_prefix_caching","enable_lora"):
        drop(cmd,"--vllm_"+k)
    for k,val in dict(vllm_mode="server",vllm_server_host="127.0.0.1",
                      vllm_server_port=rp,vllm_server_group_port=gp,vllm_server_timeout=1200,
                      sleep_level=0,offload_model="false",offload_optimizer="false").items():
        put(cmd,"--"+k,val)
jobs = [(judge_ids,judge),(roll_ids,roll),(train_ids,cmd)]
print("OUTPUT",out,"GA and derived steps_per_generation",ga)
if full:
    print("FSDP",json.dumps(cfg))
for cards,argv in jobs:
    if argv:
        print("GPUs",cards,shlex.join(argv))
if action=="plan":
    sys.exit(0)
# Only the explicit run path imports the project, checks GPUs or starts processes.
import httpx, psutil, subprocess
from training.docscope_grpo import hybrid_pair as h
from agent import launcher
assert h.R.resolve()==root and sha(h.PROMPT)==read(B/"judge.json")["prompt"]
assert h.judge_command(jp)[1:]==judge[1:]
assert Path(arg(cmd,"--model")).is_dir() and Path(arg(cmd,"--external_plugins")).is_file()
os.environ.update(AGENT_REQUIRE_IDLE="1",AGENT_GPU_WAIT_SECONDS="0",
                  HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",NO_PROXY="127.0.0.1,localhost",
                  no_proxy="127.0.0.1,localhost")
url=f"http://127.0.0.1:{jp}/v1"
cache=out/"judge_cache"
procs=[]
def start(argv,cards,log,**env):
    launcher.check_gpus(cards)
    p=h.start(argv,cards,out/log,**env)
    procs.append(p)
    return p
def alive():
    if any(p.poll() is not None for p in procs):
        raise RuntimeError("process exited early; see logs in "+str(out))
def ready():
    until=time.monotonic()+1500
    with httpx.Client(base_url=f"http://127.0.0.1:{rp}",timeout=5,trust_env=False) as c:
        while time.monotonic()<until:
            alive()
            try:
                if c.get("/health/").is_success:
                    w=c.get("/get_world_size/").raise_for_status().json()
                    info=c.post("/get_engine_type/").raise_for_status().json()
                    assert w["world_size"]==dp*tp and info["enable_lora"]==lora
                    assert info["engine_type"]=="LLMEngine"
                    print("Rollout handshake",w,info)
                    return
            except httpx.TransportError:
                pass
            time.sleep(3)
    raise TimeoutError("rollout startup")
with contextlib.ExitStack() as stack, launcher.interrupt_handler():
    for i in sorted(ids):
        handle=stack.enter_context((h.OUT/f"gpu{i}.lock").open("a"))
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    launcher.check_gpus(ids)
    for port in ([jp,rp,gp] if server else [jp]):
        if not launcher.port_available(port):
            raise RuntimeError(f"busy port {port}")
    out.mkdir(parents=True,exist_ok=False)
    folder.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(out).free < 5*2**30 or (full and save and shutil.disk_usage(folder).free < 350*2**30):
        raise OSError("check free space for logs and checkpoint rotation")
    print("Host available GiB",psutil.virtual_memory().available/2**30)
    (out/"fsdp.json").write_text(json.dumps(cfg,indent=2))
    (out/"plan.json").write_text(json.dumps(dict(jobs=jobs,sha256=digest,folder=str(folder)),indent=2))
    (cache/"failures").mkdir(parents=True)
    h.full_retry.copy_cache(A,cache)
    fingerprints=sorted((p.name,sha(p)) for p in cache.glob("*.json"))
    (out/"cache_manifest.json").write_text(json.dumps(fingerprints))
    if len(fingerprints)!=1105:
        raise RuntimeError("original Judge cache changed; check snapshot")
    begin=time.monotonic()
    try:
        j=start(judge,judge_ids,"judge.log")
        h.readiness(j,jp,url)
        if server:
            start(roll,roll_ids,"rollout.log")
            ready()
        alive()
        t0=time.monotonic()
        tr=start(cmd,train_ids,"train.log",DOCSCOPE_REPORT=str(folder),
                 DOCSCOPE_CACHE=str(cache),DOCSCOPE_JUDGE=url)
        with (out/"resources.jsonl").open("x") as fp:
            while tr.poll() is None:
                if any(p.poll() is not None for p in procs[:-1]):
                    raise RuntimeError("judge or rollout exited")
                event=dict(seconds=time.monotonic()-t0,host_available=psutil.virtual_memory().available)
                try:
                    event["gpu_csv"]=subprocess.check_output(["nvidia-smi","-i",",".join(map(str,ids)),
                        "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits"],timeout=4,text=True).splitlines()
                except (subprocess.SubprocessError,OSError) as exc:
                    event["sampling_error"]=str(exc)
                print(json.dumps(event),file=fp,flush=True)
                try:
                    tr.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        end=time.monotonic()
        if tr.returncode:
            raise RuntimeError(f"train exit {tr.returncode}, see {out}/train.log")
        stats=h.audit(folder,B,n,16,not save)
        stats.update(wall_s=end-t0,with_startup_s=end-begin,allocated_gpus=len(ids))
        (out/"summary.json").write_text(json.dumps(stats,indent=2))
        print(stats)
        if stats["zeroed_groups"] or not stats["nonzero_gradient_steps"]:
            raise RuntimeError("inspect rewards, Judge and gradients before scaling up")
    finally:
        with launcher.cleanup_guard():
            launcher.stop_groups(procs[::-1],signal.SIGTERM,20)
PY
)
```

## 4. 逐组命令

先在同一个 Bash 里打印计划。`plan` 会在导入训练项目之前退出，输出的三条 argv 依赖函数设置的环境与临时配置，不能脱离函数单独照抄。

```bash
reasoner_bench F0 3 plan
reasoner_bench F1 3 plan
reasoner_bench F2 3 plan
reasoner_bench L1 3 plan
reasoner_bench L2 3 plan
```

以下每一行都是独立实验。一次只执行选中的一行，查看 OUTPUT 下的 train.log、rollout.log、judge.log 和 summary.json。shell 函数在前台管理本次进程，断开终端会影响任务。建议在自己的 tmux 会话内运行。中断使用 Ctrl+C，回收仅限本次创建的进程组。

```bash
reasoner_bench F0 3 run
reasoner_bench F1 3 run
reasoner_bench F2 3 run
reasoner_bench L1 3 run
reasoner_bench L2 3 run
```

F1 首先要看到 handshake 返回两个 worker、enable_lora=false，且 train.log 完成 communicator 初始化、至少一次更新后的重建和第二轮生成。每次切换部署先核对相同 qid 的模板、thinking 前缀、输入 token IDs 和图片网格。L2 要看到 enable_lora=true，并完成报告中的非零 Adapter 校验。出现 `Method execution failed`、接收端 OOM、超时、未知参数、无梯度、Judge 隔离、题序不匹配，先停在该组，检查最先报错的 worker。`/health/` 只验证服务可响应。当前命令不含未来的跨 rank 梯度探针、版本校验或逐阶段 profiler。单凭命令成功不能批准新的训练方案。

短测通过后，保持相同前 48 行。第 1–3 步预热，第 4–12 步统计。第 1 步已覆盖 9 图，最长 6120 token 在第 84 行即第 21 步。因此 F2 还需延长至至少 21 步检验形状，若要与 F1 比较则 F1 同步延长。

```bash
reasoner_bench F0 12 run
reasoner_bench F0 12 run io
reasoner_bench F1 12 run
reasoner_bench F2 12 run
reasoner_bench L1 12 run
reasoner_bench L2 12 run
reasoner_bench F1 21 run
reasoner_bench F2 21 run
```

双卡 LoRA 先诊断第 5.3 节的问题。`L0 → L1b` 测部署整体变化，`L1b → L3` 测 Adapter。以下为计划命令，验证通过才把 plan 改为 run。

```bash
reasoner_bench L0 3 plan
reasoner_bench L1b 3 plan
reasoner_bench L3 3 plan
```

### 单因素试验

选择服务稳定的 F1 或 F2 之一，下面以 F1 为例。基准均从 base 重新开始，不能叠加变更。prefix 同时设置必要的 GDN 对齐模式，graph 会同时放开 torch.compile。seq16 在 DP2 下只有 8 条/副本，需结合 dp1seq8 与 dp1 比较真正的排队变化。TP2 用一个副本接 16 条，比较 base 的两个副本共 16 条。两个副本的默认启动顺序也可能改变随机流。

```bash
reasoner_bench F1 12 plan base
reasoner_bench F1 12 plan graph
reasoner_bench F1 12 plan prefix
reasoner_bench F1 12 plan mm2
reasoner_bench F1 12 plan mm4
reasoner_bench F1 12 plan u85
reasoner_bench F1 12 plan u90
reasoner_bench F1 12 plan seq16
reasoner_bench F1 12 plan dp1seq8
reasoner_bench F1 12 plan dp1
reasoner_bench F1 12 plan tp2
```

只有显存足够才依次放大 micro。每张卡每轮生成数固定，`steps_per_generation` 由 generation_batch_size 反推，不要同时显式传两个值。Full 四卡取 micro/GA/steps 为 1/4/4、2/2/2、4/1/1。LoRA 两卡为 1/8/8、2/4/4、4/2/2。micro 从 1 到 2 通常减少一次更新的模块遍历和 AG 次数，增加单次视觉和文本激活、padding 与 logits 峰值。FSDP 每 micro 的归约次数也改变，DDP 默认仍在累积末尾归约。首轮先用 3 步。

```bash
reasoner_bench F1 3 plan mb2
reasoner_bench F1 3 plan mb4
reasoner_bench L1b 3 plan mb2
reasoner_bench L1b 3 plan mb4
```

最后再生成 94 步计划。Full 的可恢复 DCP 与末次 HF 只写到 `/media/data4/leizh/docscope_grpo_hybrid/systems_bench/<新目录>/full`。LoRA 末步只保存 Adapter。临时基准入口的目录结构与原有断点恢复启动器不同，原始 `--resume` 不能直接指向它。正式长跑前要将选定方案接入原启动器并做恢复测试。

```bash
reasoner_bench F0 94 plan production
reasoner_bench F1 94 plan production
reasoner_bench F2 94 plan production
reasoner_bench L1 94 plan production
reasoner_bench L2 94 plan production
```

## 5. 离线读数

以下脚本只读取新基准目录，不需要 GPU。传给它的根目录可放多组实验。输出 mean/p50/p95 step、预热后的框架窗口速度、含保存的墙钟、独占卡成本、同分比例、非零梯度步和采样显存。短于 4 步时只看排错指标。`step_time` 不是包含所有 I/O 的时间，不能当成纯采样速度。`with_startup_s` 计入服务预热，不含收尾回收和事后校验。显存监控以训练进程为窗口，另需 profiler 捕捉服务启动和短时峰值。

```bash
cd /media/data5/leizh/longdoc/longdoc
python3 - output/docscope_grpo_hybrid/systems_bench <<'PY'
import json, sys, statistics, math
from pathlib import Path
def rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)
for path in sorted(Path(sys.argv[1]).glob("*/summary.json")):
    d=path.parent
    meta=json.loads((d/"plan.json").read_text())
    s=json.loads(path.read_text())
    f=Path(meta["folder"])
    z=[x for x in rows(f/"logging.jsonl") if "grad_norm" in x]
    assert len(z)==s["steps"] and all(math.isfinite(float(x[k])) for x in z for k in ("loss","reward","grad_norm"))
    warm=z[3:]
    a=sorted(x["step_time"] for x in warm)
    r=dict(wall_s=s["wall_s"],train_wall_s_per_step=s["wall_s"]/len(z),
           allocated_gpu_hours_per_1k=s["with_startup_s"]*s["allocated_gpus"]/3600*1000/(16*len(z)),
           same_reward_fraction=1-s["mixed_groups"]/s["groups"],quarantine=s["zeroed_groups"],
           nonzero_steps=s["nonzero_gradient_steps"],mean_reward=statistics.mean(x["reward"] for x in z))
    if a:
        r.update(mean=statistics.mean(a),p50=statistics.median(a),p95=a[math.ceil(len(a)*.95)-1],
                 step_window_completions_s=16*len(a)/sum(a),
                 step_window_output_tokens_s=16*sum(x["completions/mean_length"] for x in warm)/sum(a))
    peak={}
    for rec in rows(d/"resources.jsonl"):
        for item in rec.get("gpu_csv",[]):
            i,m,u,w=map(str.strip,item.split(","))
            if m.isdigit():
                peak[i]=max(peak.get(i,0),int(m))
    print(d.name,json.dumps(dict(r,peak_mib=peak),ensure_ascii=False))
PY
```

判断胜负前对齐 cache_manifest.json、各自 args.json、题序和实际输出 token 数。含保存对照额外核对单次保存前后的进度间隔和末步退出时间。计时命令采用秒级整卡采样，没有替代 profiler。若服务和训练均有异常，先保留日志并检查 telemetry 缺失，不能把缺失采样填为 0。
