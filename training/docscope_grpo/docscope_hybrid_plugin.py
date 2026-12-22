"""Entry point loaded via ms-swift --external_plugins."""

import json
import time
from collections import Counter
from functools import wraps
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map
from swift.rewards import ORM, orms

from training.docscope_grpo.hybrid_reward import rewards


class DocScopeHybrid(ORM):
    def __call__(self, completions, solution, trainer_state=None, **kwargs):
        return rewards(completions, solution, trainer_state)


orms["docscope_hybrid"] = DocScopeHybrid


class DocScopeExport(TrainerCallback):
    """Keep sharded restart states until the final, evaluation-ready HF export."""

    def on_train_begin(self, args, state, control, **kwargs):
        plugin = self.trainer.accelerator.state.fsdp_plugin
        if plugin.state_dict_type.name != "SHARDED_STATE_DICT" or args.save_only_model:
            raise RuntimeError("Expected FSDP sharded checkpoints with optimizer state")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == state.max_steps:
            plugin = self.trainer.accelerator.state.fsdp_plugin
            # Accelerate only builds new configs when the previous ones are unset.
            plugin.state_dict_config = plugin.optim_state_dict_config = None
            plugin.set_state_dict_type("FULL_STATE_DICT")
            args.save_only_model = True
            control.should_save = True
        return control


callbacks_map["docscope_export"] = DocScopeExport


class FullLLMMonitor(TrainerCallback):
    """Opt-in guard and per-rank host timings. Timings may overlap."""

    train_merger = False

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        plugin = trainer.accelerator.state.fsdp_plugin
        if plugin.state_dict_type.name != "FULL_STATE_DICT" or not args.save_only_model:
            raise RuntimeError("Full-LLM requires a model-only FULL_STATE_DICT export")
        counts = Counter()
        for name, param in trainer.accelerator.unwrap_model(
            trainer.model
        ).named_parameters():
            merger = "visual.merger." in name
            frozen = "visual." in name and not (merger and self.train_merger)
            if frozen == param.requires_grad:
                raise RuntimeError(
                    f"Unexpected trainable scope: {name}, requires_grad={param.requires_grad}"
                )
            kind = "frozen" if frozen else "merger" if merger else "trainable"
            counts[kind] += param.numel()
        if not counts["frozen"] or not counts["trainable"] or (self.train_merger and not counts["merger"]):
            raise RuntimeError(f"Missing model components: {counts}")
        rank = trainer.accelerator.process_index
        self.path = Path(args.output_dir) / f"timings_rank{rank}.jsonl"
        self.times = Counter()
        if rank == 0:
            print(
                "P3 LLM + merger parameters" if self.train_merger else "Full-LLM parameters",
                dict(counts),
                "policy",
                type(plugin.cpu_offload).__name__,
                flush=True,
            )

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
            "_move_model_to_vllm",
            "_server_rollout",
            "_compute_rewards_per_func",
            "_prepare_batch_inputs",
            "_compute_advantages",
            "compute_loss",
        ):
            timed(trainer, name)
        timed(trainer.accelerator, "backward")

    def on_step_begin(self, args, state, control, **kwargs):
        self.times.clear()
        self.start = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.optim_start = time.perf_counter()

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.times["optimizer"] = time.perf_counter() - self.optim_start

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.perf_counter() - self.start
        with self.path.open("a") as log:
            print(
                json.dumps(
                    {"step": state.global_step, "wall_s": elapsed, "host_s": self.times}
                ),
                file=log,
            )
        self.save_start = time.perf_counter()

    def on_save(self, args, state, control, **kwargs):
        with self.path.open("a") as log:
            print(
                json.dumps(
                    {
                        "step": state.global_step,
                        "post_step_save_s": time.perf_counter() - self.save_start,
                    }
                ),
                file=log,
            )


callbacks_map["docscope_full_llm"] = FullLLMMonitor


class P3Monitor(FullLLMMonitor):
    train_merger = True


callbacks_map["docscope_p3"] = P3Monitor
