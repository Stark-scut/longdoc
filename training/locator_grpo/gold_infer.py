"""Serve the frozen LoRA-962 merge once on two GPUs for the DocScope Gold pass."""

import os
import signal
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from uuid import uuid4

from agent import launcher
from agent.client import Client, Failure
from agent.config import defaults
from agent.evidence import EvidenceMemory
from agent.reasoner import ReasonerProtocolFailure, reason
from training.docscope_grpo import hybrid_pair as pair
from training.docscope_grpo.prepare import MAX_IMAGES

from . import data
from .session import REASONER, Audit


def config(port):
    cfg = defaults()
    cfg.update(reasoner_v5c=True, model_path=str(data.MERGED), max_model_len=65536)
    cfg["roles"]["reasoner"].update(
        model=REASONER, url=f"http://127.0.0.1:{port}/v1", thinking=False, max_tokens=8192
    )
    # DocScope T1 already bounds the combined number of full pages and crops.
    cfg["server"].update(
        max_images=MAX_IMAGES,
        gpu_memory_utilization=0.90,
        max_num_batched_tokens=4096,
        mm_processor_cache_gb=3.0,
    )
    return cfg


def command(gpu_ids, port, concurrency):
    if len(gpu_ids) != 2 or any(type(i) is not int or i < 0 for i in gpu_ids) or gpu_ids[0] == gpu_ids[1]:
        raise ValueError("Gold inference expects two distinct nonnegative GPU IDs")
    if type(port) is not int or not 1 <= port <= 65535 or type(concurrency) is not int or concurrency < 1:
        raise ValueError("Expected a valid port and positive total concurrency")
    cfg = config(port)
    # The shared launcher reads the primary model alias from roles.locator.
    cfg["roles"] = {"locator": cfg["roles"]["reasoner"]}
    cmd = launcher.server_command(cfg, port, concurrency, tensor_parallel_size=2)
    cmd[cmd.index("--default-chat-template-kwargs") + 1] = '{"enable_thinking":false}'
    return cmd


class GoldAudit(Audit):
    recovery = finish_reason = raw = None

    def emit(self, event, **kw):
        if event == "reasoner_recovery":
            self.recovery = kw["route"]
        elif event == "llm_response":
            choices = kw["response"].get("choices")
            if choices:
                self.finish_reason = choices[0].get("finish_reason")
                self.raw = (choices[0].get("message") or {}).get("content")


def ask(row, document, cfg, transport=None):
    """Use the Agent's versioned Gold memory, multimodal rendering and JSON recovery."""
    memory = EvidenceMemory(document)
    pages = row["pages"]
    memory.read_pages.update(pages)
    memory.store(pages)
    audit = GoldAudit()
    with closing(Client(cfg, audit, transport)) as client:
        try:
            reply = reason(row["question"], memory, client, v2=True)
            result = {"status": reply["status"], "answer": reply.get("answer")}
        except Failure as exc:
            # A model can emit unparseable content. Service failures must abort
            # the pass so they cannot silently remove a question from the pool.
            if not isinstance(exc, ReasonerProtocolFailure) and exc.code not in {
                "empty_reasoner_response",
                "output_truncated",
            }:
                raise RuntimeError(f"Gold {row['qid']} failed ({exc.code}): {exc}") from exc
            result = {"status": "protocol_error", "answer": None, "raw": audit.raw, "error": exc.code}
    return dict(
        result,
        qid=row["qid"],
        pages=list(memory.snapshot().pages),
        usage=dict(audit.usage),
        seconds=audit.seconds["reasoner"],
        attempts=audit.requests["reasoner"],
        recovery=audit.recovery,
        finish_reason=audit.finish_reason,
    )


def run(root, rows, plan, gpu_ids, port, concurrency, on_result):
    """Run only pending questions. Persist each completion via the main-thread callback."""
    cmd = command(gpu_ids, port, concurrency)
    if not rows:
        return
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate Gold question ID")
    needed = {r["doc_id"] for r in rows}
    print(f"Checking pages, OCR and crops for {len(needed)} PDFs before starting vLLM.", flush=True)
    docs = data.documents({"documents": {k: plan["documents"][k] for k in sorted(needed)}})
    cfg = config(port)
    previous = os.environ.get("AGENT_REQUIRE_IDLE")
    os.environ["AGENT_REQUIRE_IDLE"] = "1"
    try:
        launcher.check_gpus(gpu_ids)
    finally:
        if previous is None:
            del os.environ["AGENT_REQUIRE_IDLE"]
        else:
            os.environ["AGENT_REQUIRE_IDLE"] = previous
    if not launcher.port_available(port):
        raise RuntimeError(f"Gold vLLM port {port} is already in use")
    log = root / "servers" / uuid4().hex / "server0" / "server.log"
    log.parent.mkdir(parents=True)
    jobs = []
    with launcher.interrupt_handler(), ThreadPoolExecutor(max_workers=concurrency) as pool:
        try:
            jobs.append(pair.start(cmd, gpu_ids, log))
            launcher.wait_ready(jobs, [port], cfg, 1800, expected_models=[REASONER])
            todo = iter(rows)
            active = {}
            while True:
                if jobs[0].poll() is not None:
                    raise RuntimeError(f"Gold vLLM exited. Inspect {log}")
                while len(active) < concurrency and (row := next(todo, None)) is not None:
                    active[pool.submit(ask, row, docs[row["doc_id"]], cfg)] = row
                if not active:
                    break
                finished, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in finished:
                    row = active.pop(future)
                    result = future.result()
                    on_result(row, dict(result, gpu_ids=gpu_ids))
        finally:
            # Stop the owned server before waiting for any interrupted HTTP calls.
            with launcher.cleanup_guard():
                launcher.stop_groups(jobs, signal.SIGTERM, 20)
