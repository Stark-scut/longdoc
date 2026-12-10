"""Compare the legacy and required-scope tool protocols on captured Locator requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

import httpx
from tokenizers import Tokenizer

from agent.client import Failure, completed
from agent.launcher import cleanup_guard, interrupt_handler, port_available, stop_groups, wait_ready
from agent.logging import Assets, atomic, read
from agent.loop import assistant_message, validate_history
from agent.tools import REASONER_ARGUMENTS, schemas
from evaluations.agent.replay_locator_budgets import BUDGETS, OUTPUT as SOURCE, ROOT


# Response event sequences in the two saved attempts. Sample 76 is a control.
RESPONSES = {
    2048: {37: 52, 76: 9, 492: 29, 665: 42, 978: 72},
    4096: {37: 57, 76: 9, 492: 32, 665: 24, 978: 67},
}
OUTPUT = ROOT / "output/agent/locator_call_reasoner_scope_replay"


def load_request(arm, row, budget, index):
    trace = arm / "samples" / f"sample_{index:04d}" / Path(row["agent_trace"]).name
    requests = {}
    memory_pages = []
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "tool_result":
                memory_pages = event["outcome"].get("evidence_pages", memory_pages)
            if event["event"] == "llm_request" and event["role"] == "locator":
                requests[event["request_id"]] = (event, memory_pages)
            if event["sequence"] == RESPONSES[budget][index]:
                response = event
                break
        else:
            raise ValueError(f"Locator response missing in {trace}")
    if response["event"] != "llm_response" or response["role"] != "locator":
        raise ValueError(f"Expected a Locator response at the selected event in {trace}")
    request, memory_pages = requests[response["request_id"]]
    if request["body"].get("thinking_token_budget") != budget:
        raise ValueError(f"Unexpected Locator thinking budget in {trace}")
    return request, {
        "trace": str(trace), "index": index, "thinking_token_budget": budget,
        "round": request["round"], "request_sequence": request["sequence"],
        "original_request_id": request["request_id"],
        "original_response_sequence": response["sequence"],
        "original_finish_reason": response["response"]["choices"][0]["finish_reason"],
        "memory_pages": memory_pages,
    }


def with_required_scope(body):
    body = deepcopy(body)
    reasoner = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "call_reasoner")
    current = next(tool["function"] for tool in schemas(1) if tool["function"]["name"] == "call_reasoner")
    for field in ("parameters", "description"):
        reasoner[field] = current[field]
    for message in body["messages"]:
        if (message["role"] == "system" or
                (message["role"] == "user" and isinstance(message["content"], str)
                 and message["content"].startswith("Controller protocol correction:"))):
            message["content"] = message["content"].replace("call_reasoner with {}", 'call_reasoner with {"scope":"all"}')
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if function["name"] == "call_reasoner" and re.fullmatch(r"\s*\{\s*\}\s*", function["arguments"]):
                function["arguments"] = json.dumps(REASONER_ARGUMENTS, separators=(",", ":"))
    return body


def response_metrics(result, body, metadata, tokenizer, decoded):
    choice = result["choices"][0]
    whitespace_tokens = 0
    for token_id in reversed(choice["token_ids"]):
        if not tokenizer.decode([token_id], skip_special_tokens=False).isspace():
            break
        whitespace_tokens += 1
    action = decoded.partition("</think>")[2] if "</think>" in decoded else decoded
    opened = action.count("<tool_call>")
    closed = action.count("</tool_call>")
    blocks = [block.strip() for block in re.findall(r"<tool_call>(.*?)</tool_call>", action, re.DOTALL)]
    calls = choice["message"].get("tool_calls") or []
    positions = [i for i, call in enumerate(calls) if call["function"]["name"] == "call_reasoner"]
    expected = REASONER_ARGUMENTS if metadata["protocol"] == "scope" else {}
    args_valid = None
    dispatch = "not_requested"
    if positions:
        validity = []
        for i in positions:
            try:
                validity.append(json.loads(calls[i]["function"]["arguments"]) == expected)
            except (ValueError, TypeError):
                validity.append(False)
        args_valid = all(validity)
        try:
            assistant = assistant_message(completed(result)["message"])
            validate_history([*body["messages"], assistant], allow_pending=True)
        except Failure as exc:
            dispatch = exc.code
        else:
            if positions[0] > 0:
                dispatch = "depends_on_prior_tools"
            elif not validity[0]:
                dispatch = "invalid_arguments"
            elif not metadata["memory_pages"]:
                dispatch = "empty_evidence"
            else:
                dispatch = "ready"
    return {
        "finish_reason": choice["finish_reason"], "captured_tokens": len(choice["token_ids"]),
        "completion_tokens": result["usage"]["completion_tokens"], "trailing_whitespace_tokens": whitespace_tokens,
        "tool_blocks_opened": opened, "tool_blocks_closed": closed,
        "all_tool_blocks_closed": (
            len(blocks) == opened == closed and action.count("<function=") == action.count("</function>") == opened
            and all(block.startswith("<function=") and block.endswith("</function>") for block in blocks)
        ) if opened or closed else None,
        "reasoner_arguments_valid": args_valid, "reasoner_dispatch": dispatch,
    }


def capture(url, directory, request, body, metadata, tokenizer):
    directory.mkdir(parents=True, exist_ok=True)
    atomic(directory / "source_request.json", metadata)
    try:
        timeout = httpx.Timeout(request["timeout"], connect=10)
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            response = client.post(url, json={**body, "return_token_ids": True})
        if not response.is_success:
            raise ValueError(f"vLLM HTTP {response.status_code}: {response.text[:500]}")
        result = response.json()
        atomic(directory / "response.json", result)
        choice = result["choices"][0]
        token_ids = choice.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError("vLLM returned no generated token IDs. See response.json.")
        decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
        (directory / "generated.txt").write_bytes(decoded.encode("utf-8"))
        metadata.update(response_metrics(result, body, metadata, tokenizer, decoded))
    except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
        metadata["error"] = str(exc)
    atomic(directory / "summary.json", metadata)
    return metadata


def replay(options, plan, config, command, tokenizer):
    output = options.output_dir
    server_dir = output / "server0"
    server_dir.mkdir(parents=True)
    servers = []
    all_results = []
    url = f"http://127.0.0.1:{options.port}/v1/chat/completions"
    pool = ThreadPoolExecutor(max_workers=options.concurrency)
    with TemporaryDirectory(prefix="longdoc_locator_tokens_") as cache:
        env = os.environ.copy()
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NPROC_PER_NODE"):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES=str(options.gpu_id), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   VLLM_USE_V2_MODEL_RUNNER="0", TRITON_CACHE_DIR=f"{cache}/triton",
                   TORCHINDUCTOR_CACHE_DIR=f"{cache}/torchinductor", VLLM_CACHE_ROOT=f"{cache}/vllm")
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        env.setdefault("NCCL_IB_DISABLE", "1")
        env.setdefault("NCCL_NET", "Socket")
        env.setdefault("OMP_NUM_THREADS", "4")
        env["LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get("LIBRARY_PATH", "")
        try:
            with interrupt_handler():
                with (server_dir / "server.log").open("w", encoding="utf-8") as log:
                    servers.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                    stderr=subprocess.STDOUT, start_new_session=True))
                print(f"Starting vLLM on GPU {options.gpu_id}. Log: {server_dir / 'server.log'}", flush=True)
                wait_ready(servers, [options.port], config, timeout=1200)
                for budget in BUDGETS:
                    print(f"Replaying {len(plan[budget])} saved requests for budget {budget}.", flush=True)
                    futures = [pool.submit(capture, url, *args, tokenizer) for args in plan[budget]]
                    for future in as_completed(futures):
                        item = future.result()
                        all_results.append(item)
                        atomic(output / "summary.json", all_results)
                        outcome = item.get("error") or (
                            f"{item['original_finish_reason']} -> {item['finish_reason']}; "
                            f"{item['captured_tokens']} token IDs")
                        print(f"{item['protocol']}, budget {budget}, sample {item['index']}: {outcome}", flush=True)
        finally:
            with cleanup_guard():
                stop_groups(servers, signal.SIGTERM, 15)
                pool.shutdown(cancel_futures=True)
    keys = ("protocol", "thinking_token_budget", "index", "round", "finish_reason", "completion_tokens",
            "trailing_whitespace_tokens", "all_tool_blocks_closed", "reasoner_arguments_valid", "reasoner_dispatch")
    header = ["Protocol", "Budget", "Sample", "Round", "Finish", "Tokens", "Trailing whitespace tokens",
              "Tool blocks closed", "Reasoner arguments valid", "Reasoner dispatch"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for item in sorted(all_results, key=lambda value: (value["thinking_token_budget"], value["index"], value["protocol"])):
        values = [str(item[key]) if item.get(key) is not None else "—" for key in keys]
        if "error" in item:
            values[4] = "request error"
        lines.append("| " + " | ".join(values) + " |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Comparison saved to {output / 'comparison.md'}", flush=True)
    return int(any("error" in item for item in all_results))


def check_grammar(legacy):
    import xgrammar as xgr

    vocab = [bytes([value]) for value in range(256)]
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW))
    prefix = "<tool_call>\n<function=call_reasoner>\n"
    close = "</function>\n</tool_call>"
    cases = {
        "template-native empty call": prefix + close,
        "empty call with a blank line": prefix + "\n" + close,
        "scope=all": prefix + "<parameter=scope>\nall\n</parameter>\n" + close,
        "scope=other": prefix + "<parameter=scope>\nother\n</parameter>\n" + close,
    }
    for protocol, body in (("legacy", legacy), ("scope", with_required_scope(legacy))):
        tag = xgr.get_model_structural_tag(model="qwen_3_coder", tools=body["tools"],
                                         tool_choice=body["tool_choice"], reasoning=False)
        grammar = compiler.compile_structural_tag(tag)
        print(f"Qwen XML grammar ({protocol}, tool_choice={body['tool_choice']}):")
        for label, raw in cases.items():
            matcher = xgr.GrammarMatcher(grammar)
            complete = matcher.accept_string(raw) and matcher.is_completed()
            print(f"  {label}: {'complete' if complete else 'rejected or incomplete'}")
        matcher = xgr.GrammarMatcher(grammar)
        if not matcher.accept_string(prefix):
            raise ValueError("Grammar rejected the call_reasoner opening tag.")
        spaces = 0
        while spaces < 8192 and matcher.accept_string(" "):
            spaces += 1
        print(f"  Consecutive spaces accepted immediately after the opening tag: {spaces}/8192")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--port", type=int, default=18073)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", choices=("both", "legacy", "scope"), default="both")
    parser.add_argument("--dry-run", action="store_true", help="Verify the saved requests and images on CPU")
    parser.add_argument("--check-grammar", action="store_true", help="Run the CPU grammar diagnosis and exit")
    options = parser.parse_args()
    options.output_dir = options.output_dir.resolve()
    if (options.gpu_id < 0 or options.concurrency < 1 or not 1 <= options.port <= 65535
            or not 0 < options.gpu_memory_utilization < 1):
        parser.error("Check the GPU ID, port, concurrency and GPU memory fraction.")
    try:
        protocols = ("legacy", "scope") if options.protocol == "both" else (options.protocol,)
        plan = {}
        for budget in BUDGETS:
            arm = SOURCE / f"budget{budget}"
            rows = {row["_sample_index"]: row for row in read(arm / "merged.json")}
            if not (arm / "assets").is_dir():
                raise ValueError(f"Missing captured images in {arm / 'assets'}")
            assets = Assets(arm / "assets")
            plan[budget] = []
            for index in RESPONSES[budget]:
                request, metadata = load_request(arm, rows[index], budget, index)
                if options.check_grammar:
                    check_grammar(request["body"])
                    return 0
                for protocol in protocols:
                    packed = with_required_scope(request["body"]) if protocol == "scope" else request["body"]
                    validate_history(packed["messages"])
                    body = assets.unpack(packed)
                    destination = options.output_dir / protocol / f"budget{budget}" / f"sample_{index:04d}"
                    plan[budget].append((destination, request, body, {**metadata, "protocol": protocol}))
                print(f"Budget {budget}, sample {index}, round {metadata['round']}, "
                      f"saved finish: {metadata['original_finish_reason']}", flush=True)
        config = read(SOURCE / "budget2048" / "run_config.json")["config"]
        tokenizer = Tokenizer.from_file(str(Path(config["model_path"]) / "tokenizer.json"))
        print(f"Prepared {sum(map(len, plan.values()))} requests. Output: {options.output_dir}", flush=True)
        if options.dry_run:
            return 0
        if not port_available(options.port):
            raise ValueError(f"Port {options.port} is in use. Choose another --port.")
        command = read(SOURCE / "server0" / "launch.json")["command"]
        command[0] = sys.executable
        command[command.index("--port") + 1] = str(options.port)
        command[command.index("--gpu-memory-utilization") + 1] = str(options.gpu_memory_utilization)
        options.output_dir.mkdir(parents=True)
        return replay(options, plan, config, command, tokenizer)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
