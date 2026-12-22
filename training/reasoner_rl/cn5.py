"""cn5 single-host sampler and bounded dispatcher for the three P0 tasks."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

import psutil
from agent.logging import read, atomic, stamp

R = Path(__file__).resolve().parents[2]
O = R / "output/cn5_p0_20261215"
S = O / "scheduler"
S.mkdir(parents=True, exist_ok=True)
END = datetime.fromisoformat("2026-12-15T16:37:11+00:00").timestamp()
GIB = 2**30
PROFILES = {
    "cuda": (1, 1, "training.reasoner_rl.cuda_probe"),
    "replay": (2, 3, "evaluations.agent.run_locator_c"),
    "full": (2, 3, "evaluations.agent.run_locator_c"),
    "index": (1, 1, "training.reasoner_rl.doc_agent"),
    "collect": (2, 3, "training.reasoner_rl.doc_agent"),
    "sample": (1, 1, "training.reasoner_rl.run_rl"),
    "smoke": (1, 1, "training.reasoner_rl.run_rl"),
    "validate": (1, 1, "training.reasoner_rl.run_rl"),
    "train": (1, 1, "training.reasoner_rl.run_rl"),
}
def log(name, **data):
    with (S / (name+".jsonl")).open("a") as f:
        print(json.dumps(dict(time=stamp(),**data)), file=f)

def lock(name):
    handle = (S / (name + ".lock")).open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle

_handles = {}

def snapshot():
    # Retain NVML handles between polls. Repeated nvidia-smi startup on this host
    # takes up to tens of seconds when the driver is cold. No CUDA context here.
    import pynvml as nv
    if not _handles:
        nv.nvmlInit()
        devices = {str(i): nv.nvmlDeviceGetHandleByIndex(i) for i in range(7)}
        _handles.update(devices)
    gpus = {}
    for i,h in _handles.items():
        assert int(i)==nv.nvmlDeviceGetIndex(h)
        pids = [[p.pid,(p.usedGpuMemory or 0)//2**20] for p in nv.nvmlDeviceGetComputeRunningProcesses(h)]
        gpus[i] = dict(uuid=nv.nvmlDeviceGetUUID(h),free=nv.nvmlDeviceGetMemoryInfo(h).free//2**20,
                       util=nv.nvmlDeviceGetUtilizationRates(h).gpu,pids=pids)
    return gpus

def idle(g):
    return g["free"]>47000 and g["util"]<5 and not g["pids"]

def owner(pid, token):
    try:
        return psutil.Process(pid).environ().get("CN5_RUN_TOKEN")==token
    except (psutil.Error,OSError):
        return not psutil.pid_exists(pid)

def identity(p):
    return dict(pid=p.pid,start=p.create_time(),command=p.cmdline())

def launch(task, count, available, cards):
    jobid = task+"_"+time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6]
    ids = available[:count]
    locks = [lock("gpu"+i) for i in ids]
    fresh = snapshot()
    if not all(idle(fresh[i]) and fresh[i]["uuid"]==cards[i]["uuid"] for i in ids):
        raise RuntimeError("Occupancy changed")
    token = uuid.uuid4().hex
    env = dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=",".join(ids),
               CN5_IDS=",".join(ids),CN5_UUIDS=",".join(cards[i]["uuid"] for i in ids),
               CN5_RUN_TOKEN=token,CN5_JOB=jobid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",VLLM_USE_V2_MODEL_RUNNER="0")
    cmd=[sys.executable,"-B","-u","-m",PROFILES[task][2],task]
    path=S/(jobid+".log")
    with path.open("x") as f:
        child=subprocess.Popen(cmd,cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                               start_new_session=True,pass_fds=tuple(h.fileno() for h in locks))
    meta=dict(job=jobid,task=task,gpus=ids,uuids=env["CN5_UUIDS"],log=str(path),**identity(psutil.Process(child.pid)))
    log("events",event="start",**meta)
    return dict(proc=child,token=token,meta=meta,locks=locks,stopping=None)

def stop(job, reason):
    if job["stopping"]:
        return
    p=job["proc"]
    if p.poll() is None:
        proc=psutil.Process(p.pid)
        if identity(proc)!={k:job["meta"][k] for k in ("pid","start","command")} or not owner(p.pid,job["token"]):
            raise RuntimeError("Refusing signal due to process mismatch")
        log("events",event="stopping",reason=reason,**job["meta"])
        job["stopping"]=reason
        p.terminate()  # this verified supervisor owns and reaps its own children

def monitor(end):
    singleton=lock("monitor")
    if socket.gethostname()!="cn5":
        raise ValueError("cn5 only")
    current=identity(psutil.Process())
    atomic(S/"monitor.json",current)
    jobs={}
    running=True
    failures=0
    since={}
    cards={}
    last=0
    def done(*_):
        nonlocal running
        running=False
    signal.signal(signal.SIGTERM,done)
    signal.signal(signal.SIGINT,done)
    log("events",event="monitor",**current)
    try:
        while running or jobs:
            now=time.time()
            if now>=end-90 or (S/"STOP").exists():
                running=False
            for task,j in list(jobs.items()):
                rc=j["proc"].poll()
                if rc is not None:
                    log("events",event="finish",rc=rc,reason=j["stopping"],**j["meta"])
                    atomic(S/(task+".result.json"),dict(**j["meta"],rc=rc,reason=j["stopping"],time=stamp()))
                    del jobs[task]
                    j["locks"].clear()
                    for i in j["meta"]["gpus"]:
                        since.pop(i,None)
                elif not running or (S/(task+".stop")).exists():
                    stop(j,"stopped or budget")
            if running and now-last>=30:
                try:
                    fresh=snapshot()
                    now=time.time()
                    if now-last>45:
                        since.clear()
                    for i,g in fresh.items():
                        if not idle(g) or cards.get(i,{}).get("uuid")!=g["uuid"]:
                            since.pop(i,None)
                        if idle(g):
                            since.setdefault(i,now)
                    cards=fresh
                    failures=0
                except Exception as err:
                    log("events",event="snapshot_error",error=repr(err))
                    since.clear()
                    failures+=1
                    if failures>=3:
                        running=False
                last=now
                free=shutil.disk_usage(R).free/GIB
                tmp=shutil.disk_usage("/tmp").free/GIB
                busy={i for j in jobs.values() for i in j["meta"]["gpus"]}
                conflict=False
                for j in jobs.values():
                    if any(not owner(pid,j["token"]) for i in j["meta"]["gpus"] for pid,_ in cards[i]["pids"]):
                        stop(j,"GPU contention")
                        conflict=True
                    if free<32 or tmp<2:
                        stop(j,"disk reserve")
                eligible=sorted(i for i in since if now-since[i]>=180 and i not in busy)
                state=dict(timestamp=now,time=stamp(),disk_gib=round(free,2),tmp_gib=round(tmp,2),cards=cards,
                           eligible=eligible,consecutive={i:int(now-since[i]) for i in since},
                           active=[j["meta"] for j in jobs.values()],errors=failures)
                atomic(S/"state.json",state)
                log("samples",**{k:v for k,v in state.items() if k!="time"})
                if not conflict and not any(j["stopping"] for j in jobs.values()) and running and free>=34 and tmp>=3 and not failures:
                    for task,(lo,hi,_) in PROFILES.items():
                        q=S/(task+".queue")
                        if task in jobs or not q.exists() or (S/(task+".stop")).exists():
                            continue
                        if task in ("train","smoke","sample","validate") and any(t in jobs for t in ("replay","full","collect")):
                            continue
                        limit=min(int(q.read_text().strip() or hi),hi,3-len(busy),len(eligible))
                        if limit<lo:
                            continue
                        try:
                            j=launch(task,limit,eligible,cards)
                        except Exception as err:
                            log("events",event="defer",task=task,error=repr(err))
                            since.clear()
                            break
                        jobs[task]=j
                        q.rename(S/(j["meta"]["job"]+".request"))
                        break
            if running or jobs:
                time.sleep(1)
    finally:
        for j in jobs.values():
            stop(j,"monitor exit")
        for j in jobs.values():
            j["proc"].wait()
        log("events",event="monitor_end",**current)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["start","monitor","queue","stop","status"])
    p.add_argument("task",choices=list(PROFILES)+["all"],nargs="?",default="all")
    p.add_argument("--cards",type=int)
    p.add_argument("--end",type=float,default=END,help="absolute Unix time")
    a=p.parse_args()
    if a.action=="start":
        with (S/"monitor.log").open("a") as f:
            child=subprocess.Popen([sys.executable,"-B","-u","-m",__spec__.name,"monitor","--end",str(a.end)],
                                   cwd=R,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print("monitor pid",child.pid)
    elif a.action=="monitor":
        monitor(a.end)
    elif a.action=="queue":
        lo,hi,_=PROFILES[a.task]
        n=a.cards or hi
        assert lo<=n<=hi
        for path in [S/(a.task+".stop")]:
            if path.exists():
                path.rename(S/(path.name+"."+str(time.time_ns())))
        atomic(S/(a.task+".queue"),n)
    elif a.action=="stop":
        (S/("STOP" if a.task=="all" else a.task+".stop")).touch()
    else:
        print(json.dumps(read(S/"state.json"),indent=2))
        print([q.name for q in S.glob("*.queue")])

if __name__=="__main__":
    main()
