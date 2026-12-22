"""Read-only diagnostics for the short DocScope LoRA runs (ms-swift 4.5)."""

import hashlib
import json
import time
from collections import Counter
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from swift.callbacks import TrainerCallback, callbacks_map

from training.docscope_grpo.lora_checks import check_step

EXPECTED_PARAMS = 43278336


@torch.no_grad()
def digest(params, gradients=False):
    """Hash every trainable tensor, including the set of missing gradients.

    Use one packed byte transfer. Avoid materializing FP32 copies of the adapter.
    """
    h = hashlib.sha256()
    chunks = []
    for name, p in params:
        v = p.grad if gradients else p
        if v is None:
            h.update((name + ":none\n").encode())
            continue
        h.update(f"{name}:{v.dtype}:{tuple(v.shape)}\n".encode())
        chunks.append(v.detach().contiguous().reshape(-1).view(torch.uint8))
    if not chunks:
        raise RuntimeError("No adapter tensors to check")
    h.update(torch.cat(chunks).cpu().numpy())
    return h.hexdigest()


class LoRAProbe(TrainerCallback):
    """Observe gradients before HF clips them. Never modify or reduce gradients."""

    def setup_backend(self, model, args):
        if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
            raise TypeError(f"Expected DDP, got {type(model)}")
        original_clip = self.trainer._clip_grad_norm

        @wraps(original_clip)
        def clip(*a, **kw):
            start = time.perf_counter()
            self.inspect_ddp()
            self.times["grad_check"] += time.perf_counter() - start
            result = original_clip(*a, **kw)
            self.norm = float(result)
            return result

        self.trainer._clip_grad_norm = clip

    def inspect_ddp(self):
        self.pre_clip = digest(self.params, gradients=True)

    def on_train_begin(self, args, state, control, **kw):
        trainer = self.trainer
        self.root = Path(args.output_dir)
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        model = trainer.model_wrapped
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        size = sum(p.numel() for _, p in self.params)
        if size != EXPECTED_PARAMS or any(
            ".language_model." not in n or ".lora_" not in n for n, p in self.params
        ):
            raise RuntimeError(
                f"Unexpected trainable scope: {size}, expected LLM LoRA rank 16"
            )
        if (
            args.max_grad_norm <= 0
            or args.gradient_accumulation_steps * self.world
            != args.generation_batch_size
        ):
            raise RuntimeError("Unexpected clipping or accumulation settings")
        self.previous = digest(self.params)
        self.batch = args.generation_batch_size
        self.last_end = None
        self.setup_backend(model, args)
        postprocess = trainer._postprocess_batch

        @wraps(postprocess)
        def record(samples, batch_encoded_inputs):
            result = postprocess(samples, batch_encoded_inputs)
            # The reward matrix is global, samples and advantages are per rank.
            n = len(samples)
            start = n * self.rank
            self.local["rows"] = [
                json.loads(s.extra["solution"])["bench_row"] for s in samples
            ]
            self.local["advantages"] = (
                torch.stack([s.advantages for s in samples]).reshape(-1).tolist()
            )
            self.local["rewards"] = trainer._rewards_per_func[
                start : start + n, 0
            ].tolist()
            return result

        trainer._postprocess_batch = record

        def timed(obj, name):
            target = getattr(obj, name)

            @wraps(target)
            def measure(*a, **kw):
                if name == "_move_model_to_vllm":
                    self.sync_count += 1
                start = time.perf_counter()
                try:
                    return target(*a, **kw)
                finally:
                    self.times[name] += time.perf_counter() - start

            setattr(obj, name, measure)

        for name in (
            "_move_model_to_vllm",
            "_fast_infer",
            "_prepare_batch_inputs",
            "_compute_rewards_per_func",
            "compute_loss",
        ):
            timed(trainer, name)
        timed(trainer.accelerator, "backward")

    def on_step_begin(self, args, state, control, **kw):
        self.begin = time.perf_counter()
        self.times = Counter()
        self.sync_count = 0
        self.local = {"rank": self.rank, "before": self.previous}
        self.pre_clip, self.norm = None, None

    def on_pre_optimizer_step(self, args, state, control, **kw):
        self.opt_start = time.perf_counter()

    def on_optimizer_step(self, args, state, control, **kw):
        begin = time.perf_counter()
        self.times["optimizer"] = begin - self.opt_start
        self.previous = digest(self.params)
        self.times["param_check"] = time.perf_counter() - begin

    def on_step_end(self, args, state, control, **kw):
        step = state.global_step
        self.local.update(
            grad_sha=self.pre_clip,
            grad_norm=self.norm,
            after=self.previous,
            sync_count=self.sync_count,
            host_s=dict(self.times),
            peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        ranks = [None] * self.world
        dist.all_gather_object(ranks, self.local)
        end = time.perf_counter()
        event = {
            "step": step,
            "wall_s": end - (self.last_end or self.begin),
            "end": time.time(),
            "ranks": ranks,
        }
        self.last_end = end
        if self.rank == 0:
            with (self.root / "probe.jsonl").open("a") as f:
                print(json.dumps(event), file=f)
        check_step(event, self.batch, self.world)
        if self.rank == 0:
            print(
                f"LoRA probe step={step} grad={self.norm:.5g} wall={event['wall_s']:.1f}s "
                f"active={[r['rank'] for r in ranks if any(r['advantages'])]}",
                flush=True,
            )


class SyncProbe(LoRAProbe):
    """Compare sampled reduced gradients to independent FP32 copies of local contributions."""

    supported_world_sizes = (2,)

    def setup_backend(self, model, args):
        self.zero = bool(args.deepspeed)
        self.model = model
        self.handles = []
        self.gc = bool(model.module.is_gradient_checkpointing)
        candidates = [(n, p) for n, p in self.params if ".lora_B." in n]
        if self.world not in self.supported_world_sizes or self.batch != 16 or not candidates:
            raise RuntimeError(
                f"Expected world size in {self.supported_world_sizes}, global batch 16 and LoRA B matrices"
            )
        self.samples = [
            candidates[i]
            for i in sorted({0, len(candidates) // 2, len(candidates) - 1})
        ]
        self.buffers = [
            torch.zeros_like(p, dtype=torch.float32) for _, p in self.samples
        ]
        for (_, p), buf in zip(self.samples, self.buffers, strict=True):

            def capture(grad, buf=buf):
                # A tensor hook sees this microbatch before AccumulateGrad and reduction.
                # Returning None leaves the real gradient untouched.
                buf.add_(grad.detach())

            self.handles.append(p.register_hook(capture))

        def forward(module, inputs):
            if torch.is_grad_enabled() and module.training:
                self.local["forward_sync"].append(
                    None if self.zero else bool(module.require_backward_grad_sync)
                )

        self.handles.append(model.register_forward_pre_hook(forward))
        if not self.zero:
            super().setup_backend(model, args)
            return

        from deepspeed import DeepSpeedEngine
        from deepspeed.utils import safe_get_full_grad

        if (
            not isinstance(model, DeepSpeedEngine)
            or model.zero_optimization_stage() != 2
            or model.optimizer.cpu_offload
            or model.dp_world_size != self.world
            or model.train_batch_size() != self.batch
            or model.gradient_accumulation_steps() != args.gradient_accumulation_steps
        ):
            raise RuntimeError(
                "Expected native ZeRO-2 without CPU offload and matching batch sizes"
            )
        # Accelerate 1.15 calls engine.step() *inside* backward, before HF's
        # on_pre_optimizer_step. Read ZeRO gradients while shards still exist.
        self.original_step = model.step

        @wraps(self.original_step)
        def step(*a, **kw):
            if (
                not model.is_gradient_accumulation_boundary()
                or self.pre_clip is not None
            ):
                raise RuntimeError("Unexpected DeepSpeed step boundary")
            begin = time.perf_counter()
            self.pre_clip = self.compare_samples(safe_get_full_grad)
            self.times["grad_check"] += time.perf_counter() - begin
            start = time.perf_counter()
            result = self.original_step(*a, **kw)
            self.times["engine_step"] += time.perf_counter() - start
            self.norm = float(model.get_global_grad_norm())
            self.local["engine_steps"] = int(model.global_steps)
            self.local["skipped_steps"] = int(model.skipped_steps)
            return result

        model.step = step

    def on_step_begin(self, args, state, control, **kw):
        super().on_step_begin(args, state, control, **kw)
        for buf in self.buffers:
            buf.zero_()
        self.local.update(
            backend="zero2" if self.zero else "ddp",
            gc=self.gc,
            forward_sync=[],
            sampled_names=[n for n, _ in self.samples],
        )
        if not self.zero:
            self.local.update(
                ddp_world=dist.get_world_size(self.model.process_group),
                find_unused=self.model.find_unused_parameters,
            )

    @torch.no_grad()
    def compare_samples(self, get_grad):
        # All ranks read the same three matrices in name order. The extra
        # collective is on a diagnostic copy only. It cannot repair a missed sync.
        actual = torch.cat(
            [get_grad(p).detach().float().reshape(-1) for _, p in self.samples]
        )
        ref = torch.cat([buf.reshape(-1) for buf in self.buffers])
        local_norm = ref.norm()
        dist.all_reduce(ref)
        ref.div_(self.world)
        norm = ref.norm()
        error = (actual - ref).norm() / norm.clamp_min(1e-12)
        self.local.update(
            local_sample_norm=float(local_norm),
            reference_norm=float(norm),
            relative_error=float(error),
        )
        return digest([("sample", actual)])

    def inspect_ddp(self):
        super().inspect_ddp()
        self.compare_samples(lambda p: p.grad)

    def on_train_end(self, args, state, control, **kw):
        for handle in self.handles:
            handle.remove()
        if self.zero:
            self.model.step = self.original_step


callbacks_map["docscope_lora_probe"] = LoRAProbe
callbacks_map["docscope_sync_probe"] = SyncProbe
