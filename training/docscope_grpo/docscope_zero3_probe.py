"""Read-only Full-LLM checks during the five-step colocated ZeRO-3 run."""

import hashlib
import json
import math
import time
from collections import Counter
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from swift.callbacks import TrainerCallback, callbacks_map


def parameter_counts(model):
    # ZeRO-3 can expose zero-length local placeholders for partitioned tensors.
    counts = Counter()
    for name, p in model.named_parameters():
        frozen = name.startswith("model.visual.")
        if not frozen and not name.startswith(("model.language_model.", "lm_head.")):
            raise RuntimeError(f"Unexpected model parameter {name}")
        if p.requires_grad == frozen:
            raise RuntimeError(f"Incorrect freeze setting for {name}")
        counts["frozen" if frozen else "trainable"] += getattr(p, "ds_numel", p.numel())
    if counts != {"frozen": 456010480, "trainable": 8953803264}:
        raise RuntimeError(f"Unexpected Qwen3.5-9B scope: {counts}")
    return dict(counts)


@torch.no_grad()
def weight_samples(items):
    # TP=1. These dense down projections have matching HF/vLLM layouts.
    # Read the existing gathered views before Swift releases the ZeRO shards.
    samples = {}
    for name, tensor in items:
        for layer in (0, 16, 31):
            key = f"layers.{layer}.mlp.down_proj.weight"
            if name.endswith("." + key) and "language_model." in name:
                if tensor.ndim != 2 or tensor.numel() == 0:
                    raise ValueError(f"Missing full matrix during sync: {name}")
                sample = tensor.detach()[::17, ::29].contiguous().view(torch.uint8)
                samples[key] = hashlib.sha256(sample.cpu().numpy()).hexdigest()
    return samples


def check_event(event):
    ranks, step = event["ranks"], event["step"]
    if [r["rank"] for r in ranks] != list(range(4)):
        raise ValueError(f"Step {step}: incomplete rank records")
    fingerprints = ranks[0]["weights"]
    for rec in ranks:
        if (
            rec["sync_count"] != 1
            or rec["engine_steps"] != step
            or rec["skipped_steps"]
        ):
            raise ValueError(
                f"Step {step}: unexpected policy sync or optimizer update count"
            )
        if len(fingerprints) != 3 or rec["weights"] != fingerprints:
            raise ValueError(f"Step {step}: inconsistent rollout weights")
        if rec["rows"] != [(step - 1) * 4 + rec["rank"]] * 4:
            raise ValueError(f"Step {step}: unexpected minibatch order")
        if len(rec["rewards"]) != 4 or len(rec["advantages"]) != 4:
            raise ValueError(f"Step {step}: incomplete GRPO group")
        if not all(
            math.isfinite(v)
            for v in [rec["grad_norm"], *rec["rewards"], *rec["advantages"]]
        ):
            raise ValueError(f"Step {step}: nonfinite gradient, advantage or reward")
        if not math.isclose(rec["grad_norm"], ranks[0]["grad_norm"], rel_tol=1e-5):
            raise ValueError(f"Step {step}: inconsistent global gradient norms")
        if (len(set(rec["rewards"])) > 1) != any(rec["advantages"]):
            raise ValueError(f"Step {step}: inconsistent group rewards and advantages")
    if any(any(r["advantages"]) for r in ranks) and ranks[0]["grad_norm"] <= 0:
        raise ValueError(f"Step {step}: missing gradient with mixed rewards")


class FullZero3Probe(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        from deepspeed import DeepSpeedEngine
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        trainer = self.trainer
        model = trainer.model_wrapped
        if (
            not isinstance(model, DeepSpeedEngine)
            or model.zero_optimization_stage() != 3
            or model.dp_world_size != 4
            or dist.get_world_size() != 4
            or not model.optimizer.offload_optimizer
            or model.optimizer.offload_param
            or not isinstance(model.optimizer.optimizer, DeepSpeedCPUAdam)
            or model.train_batch_size() != 16
            or model.gradient_accumulation_steps() != 4
            or not model.module.is_gradient_checkpointing
            or args.vllm_mode != "colocate"
            or args.sleep_level != 2
            or args.offload_model
            or args.offload_optimizer
            or not args.save_only_model
        ):
            raise RuntimeError(
                "Expected four-rank ZeRO-3 with CPUAdam, GPU parameter shards and colocated vLLM"
            )
        self.rank = dist.get_rank()
        self.path = Path(args.output_dir) / "probe.jsonl"
        counts = parameter_counts(model.module)
        if self.rank == 0:
            print("Full-LLM ZeRO-3 CPUAdam", counts, flush=True)
        original_load = trainer._load_state_dict_to_vllm
        original_sync = trainer._move_model_to_vllm
        post = trainer._postprocess_batch

        @wraps(original_load)
        def load(state_dict):
            self.source.update(weight_samples(state_dict.items()))
            return original_load(state_dict)

        @wraps(original_sync)
        def sync(*a, **kw):
            self.source = {}
            start = time.perf_counter()
            result = original_sync(*a, **kw)
            weights = weight_samples(trainer.engine.inner_model.named_parameters())
            if len(weights) != 3 or weights != self.source:
                raise RuntimeError(
                    f"HF/vLLM sample mismatch: {self.source} versus {weights}"
                )
            self.local["sync_count"] += 1
            self.local["weights"] = weights
            self.times["sync"] += time.perf_counter() - start
            return result

        @wraps(post)
        def observe(samples, batch_encoded_inputs):
            result = post(samples, batch_encoded_inputs)
            start = self.rank * len(samples)
            self.local.update(
                rows=[json.loads(s.extra["solution"])["bench_row"] for s in samples],
                rewards=trainer._rewards_per_func[
                    start : start + len(samples), 0
                ].tolist(),
                advantages=torch.stack([s.advantages for s in samples])
                .reshape(-1)
                .tolist(),
            )
            return result

        trainer._load_state_dict_to_vllm = load
        trainer._move_model_to_vllm = sync
        trainer._postprocess_batch = observe

        def timed(obj, name):
            original = getattr(obj, name)

            @wraps(original)
            def measure(*a, **kw):
                start = time.perf_counter()
                try:
                    return original(*a, **kw)
                finally:
                    self.times[name] += time.perf_counter() - start

            setattr(obj, name, measure)

        for name in (
            "_fast_infer",
            "_compute_rewards_per_func",
            "_prepare_batch_inputs",
            "compute_loss",
        ):
            timed(trainer, name)
        timed(trainer.accelerator, "backward")
        # Accelerate performs DeepSpeed's actual optimizer step inside backward.
        timed(model, "step")

    def on_step_begin(self, args, state, control, **kw):
        self.times = Counter()
        self.local = {"rank": self.rank, "sync_count": 0}
        self.start = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        model = self.trainer.model_wrapped
        self.local.update(
            grad_norm=float(model.get_global_grad_norm()),
            engine_steps=int(model.global_steps),
            skipped_steps=int(model.skipped_steps),
            host_s=dict(self.times),
            peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        ranks = [None] * 4
        dist.all_gather_object(ranks, self.local)
        event = {
            "step": state.global_step,
            "ranks": ranks,
            "wall_s": time.perf_counter() - self.start,
            "end": time.time(),
        }
        if self.rank == 0:
            with self.path.open("a") as out:
                print(json.dumps(event), file=out)
        check_event(event)


callbacks_map["docscope_zero3_probe"] = FullZero3Probe
