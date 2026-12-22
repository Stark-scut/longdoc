"""Trainer-only plugin. Keep references local, verify actual model inputs and ZeRO updates."""

import json
import math
import os
from pathlib import Path

import httpx
import torch
import torch.distributed as dist
from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from swift.rlhf_trainers.utils import _ForwardRedirection
from torch.utils.checkpoint import checkpoint
from trl.trainer.utils import selective_log_softmax

from agent.logging import read
from training.docscope_grpo import structured_judge
from training.docscope_grpo.docscope_lora_probe import SyncProbe, digest
from training.locator_grpo.reward import joint_batch
from training.locator_grpo.session import f2
from training.locator_grpo.trajectory import check_tokens, configure_template, restore


def install_action_logps(trainer, chunk_size=256):
    """Bound the vocabulary projection for both old-policy and trainable logps."""
    if trainer.template.padding_free or trainer.template.sequence_parallel_size != 1:
        raise ValueError("Locator projection requires unpadded single-trajectory microbatches without SP")
    redirect = _ForwardRedirection()

    def logps(model, model_inputs, grpo_batch, compute_entropy=False):
        mask = grpo_batch.completion_mask
        k = grpo_batch.logits_to_keep
        ids = model_inputs["input_ids"]
        if compute_entropy or mask.shape != (1, k) or ids.shape[0] != 1 or not 0 < k < ids.shape[1]:
            raise ValueError("Expected one Locator response span with a prompt and entropy disabled")
        columns = mask[0].nonzero(as_tuple=True)[0]
        if not columns.numel():
            raise ValueError("Missing Locator actions")
        targets = ids[:, -k:].index_select(1, columns)
        policy = trainer.accelerator.unwrap_model(model)

        def project(hidden, labels):
            logits = policy.lm_head(hidden)
            logits.div_(trainer.temperature)
            return selective_log_softmax(logits, labels)

        def forward(**inputs):
            # Swift's GRPO helper runs the whole multimodal backbone and shifts
            # hidden states by one token, matching the targets in the last k IDs.
            inputs["use_cache"] = False
            hidden = trainer._get_last_hidden_state(policy, inputs, k)
            actions = hidden.index_select(1, columns)
            parts = []
            for h, labels in zip(actions.split(chunk_size, 1), targets.split(chunk_size, 1), strict=True):
                # Without recomputation, autograd retains every chunk's log-softmax.
                if torch.is_grad_enabled():
                    parts.append(checkpoint(project, h, labels, use_reentrant=False))
                else:
                    parts.append(project(h, labels))
            active = torch.cat(parts, dim=1)
            return active.new_zeros(mask.shape).index_copy(1, columns, active)

        # Route through the actual DeepSpeed engine, as in Swift's fused loss path.
        result = redirect(model, policy, forward, **model_inputs)
        if torch.is_grad_enabled() and ids.is_cuda:
            print(
                f"Locator pre-backward rank={dist.get_rank()} seq={ids.shape[1]} span={k} "
                f"actions={columns.numel()} chunk={chunk_size} "
                f"allocated_mib={torch.cuda.memory_allocated(ids.device) / 2**20:.0f} "
                f"peak_mib={torch.cuda.max_memory_allocated(ids.device) / 2**20:.0f}",
                flush=True,
            )
        return result, None

    trainer._get_per_token_logps_and_entropies_single = logps


class EvidenceReward(ORM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gold = read(Path(os.environ["LOCATOR_RUN"]) / "gold.json")

    def __call__(self, completions, solution, rollout_infos, **kwargs):
        scores = []
        for ref, info in zip(solution, rollout_infos, strict=True):
            qid = json.loads(ref)["qid"]
            if info["qid"] != qid:
                raise ValueError("Reward / trajectory mismatch")
            scores.append(f2(info["submitted"], self.gold[qid]))
        return scores


class JointReward(ORM):
    """Score only the answer associated with the final policy-generated call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = Path(os.environ["LOCATOR_RUN"])
        if read(self.root / "run.json").get("reward_mode") != "joint_v1":
            raise ValueError("Joint reward requires reward_mode=joint_v1")
        self.gold = read(self.root / "gold.json")
        self.answers = read(self.root / "answers.json")
        if self.answers.keys() != self.gold.keys() or any(
            ref["qid"] != qid or not ref["is_answerable"] for qid, ref in self.answers.items()
        ):
            raise ValueError("Expected matched answerable page and answer references")

    def __call__(self, completions, solution, rollout_infos, **kwargs):
        error = None
        try:
            for ref, info in zip(solution, rollout_infos, strict=True):
                if json.loads(ref)["qid"] != info["qid"]:
                    raise ValueError("Reward / trajectory mismatch")
            with httpx.Client(trust_env=False, timeout=120) as client:
                details = joint_batch(
                    rollout_infos,
                    self.gold,
                    self.answers,
                    structured_judge.from_env(client, self.root),
                    int(os.getenv("DOCSCOPE_JUDGE_CONCURRENCY", "16")),
                )
        except Exception as exc:  # All ranks must leave before Swift gathers rewards.
            if not dist.is_initialized():
                raise
            error = f"rank {dist.get_rank()}: {exc!r}"
        if dist.is_initialized():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
            if any(errors):
                raise RuntimeError(f"Joint reward failed before update: {errors}")
        for info, detail in zip(rollout_infos, details, strict=True):
            info["reward_detail"] = detail
        return [d["score"] for d in details]


class LocatorProbe(SyncProbe):
    supported_world_sizes = (2, 4)

    def setup_backend(self, model, args):
        devices = read(self.root.parent / "run.json")["devices"]["train"]
        if self.world != len(devices):
            raise ValueError(f"Expected {len(devices)} Locator ranks, got {self.world}")
        super().setup_backend(model, args)

    def on_train_begin(self, args, state, control, **kw):
        super().on_train_begin(args, state, control, **kw)
        trainer = self.trainer
        root = self.root.parent
        run = read(root / "run.json")
        if (
            not trainer.enable_server_multi_turn
            or trainer.rollout_enable_lora
            or trainer.async_generate
            or trainer.overlong_filter
            or trainer.template.padding_free
            or not self.zero
        ):
            raise ValueError("Expected synchronous server rollouts, merged LoRA and ZeRO-2")
        if state.global_step != run["start"] or (run["start"] and self.previous != run["adapter_before"]):
            raise ValueError("Restored trainer step or LoRA tensors do not match checkpoint")
        configure_template(trainer.template)
        install_action_logps(trainer)
        # Swift 4.5 normally re-encodes logging prompts without their image list.
        # Save readable native strings, never an additional forward-pass encoding.
        trainer._apply_chat_template_to_messages_list = lambda rows: [
            json.dumps(m, ensure_ascii=False) for m in rows
        ]
        plan = read(root / "pages.json")
        receive = trainer._postprocess_rollout_outputs

        def rebuild(samples, outputs):
            result = receive(samples, outputs)
            for sample in result:
                restore(sample, plan)
            return result

        trainer._postprocess_rollout_outputs = rebuild

        transfer = trainer._load_state_dict_to_vllm

        def observe_transfer(state_dict):
            for name, tensor in state_dict.items():
                if name.endswith("language_model.layers.0.mlp.down_proj.weight"):
                    self.local["sent"] = digest([(name, tensor)])
            return transfer(state_dict)

        trainer._load_state_dict_to_vllm = observe_transfer

        collect = trainer._postprocess_batch

        def validate(samples, batch_encoded_inputs):
            result = collect(samples, batch_encoded_inputs)
            error = None
            try:
                if not self.local.get("sent") or trainer._last_loaded_step != state.global_step:
                    raise ValueError("Missing merged Locator weight transfer before sampling")
                for sample, encoded in zip(samples, batch_encoded_inputs, strict=True):
                    batch = encoded["grpo_batch"]
                    check_tokens(sample, encoded["model_inputs"], batch)
                    if not torch.isfinite(batch.old_per_token_logps[batch.completion_mask]).all():
                        raise ValueError("Nonfinite training logprobs")
                self.local["trajectories"] = [s.rollout_infos for s in samples]
                if run.get("reward_mode") == "joint_v1":
                    for info, score in zip(self.local["trajectories"], self.local["rewards"], strict=True):
                        if not math.isclose(info["reward_detail"]["score"], score, abs_tol=1e-6):
                            raise ValueError("Recorded reward differs from Swift joint score")
            except (ValueError, KeyError, RuntimeError, IndexError, TypeError) as exc:
                error = repr(exc)
            errors = [None] * self.world
            dist.all_gather_object(errors, error)
            if any(errors):
                raise ValueError(f"Invalid rollout batch: {errors}")
            return result

        trainer._postprocess_batch = validate


orms["locator_f2"] = EvidenceReward
orms["locator_joint_v1"] = JointReward
callbacks_map["locator_probe"] = LocatorProbe
