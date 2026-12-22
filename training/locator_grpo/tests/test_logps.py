"""Compare the Locator projection with the installed Swift GRPO path on CPU."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
from swift.template.templates.qwen import Qwen3_5Template
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model
        self.calls = 0

    def forward(self, **kwargs):
        self.calls += 1
        return self.module(**kwargs)


class LogpsTest(unittest.TestCase):
    def test_multimodal_logps_and_lora_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.compare_projection(dtype)

    def compare_projection(self, dtype):
        # Tiny random Qwen3.5 with a real image between two sampled responses.
        config = Qwen3_5Config(
            image_token_id=80,
            vision_start_token_id=79,
            vision_end_token_id=81,
            text_config={
                "vocab_size": 96,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["full_attention"],
                "use_cache": False,
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "out_hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "patch_size": 2,
                "temporal_patch_size": 1,
                "num_position_embeddings": 16,
            },
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            base = Qwen3_5ForConditionalGeneration(config).to(dtype)
            model = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
            pixels = torch.randn(4, 12).to(dtype)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        wrapper = Wrapper(model)
        trainer = GRPOTrainer.__new__(GRPOTrainer)
        template = Qwen3_5Template.__new__(Qwen3_5Template)
        template.padding_free = False
        template.sequence_parallel_size = 1
        template.processor = None  # pixels are already encoded
        template.set_mode("train")
        trainer.template = template
        if dtype == torch.bfloat16:
            # Swift adds this Transformers 5 property when loading the real model.
            self.enterContext(
                patch.object(type(base), "visual", property(lambda m: m.model.visual), create=True)
            )
            hook = model.register_forward_pre_hook(template.pre_forward_hook, with_kwargs=True)
            self.addCleanup(hook.remove)
        trainer.accelerator = SimpleNamespace(
            unwrap_model=lambda m: m.module if m is wrapper else m, is_main_process=True
        )
        trainer.args = SimpleNamespace(report_to=[])
        trainer.is_multimodal = True
        trainer.model_kwarg_keys = inspect.signature(base.forward).parameters.keys()
        trainer.temperature = 0.8
        inputs = {
            "input_ids": torch.tensor([[10, 11, 12, 13, 14, 15, 79, 80, 81, 19, 20, 21, 22, 3]]),
            "position_ids": torch.arange(14).view(1, 1, -1).expand(3, 1, -1),
            "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }
        mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.bool)
        batch = SimpleNamespace(completion_mask=mask, logits_to_keep=mask.shape[1])

        def evaluate():
            model.zero_grad(set_to_none=True)
            lp, ent = trainer._get_per_token_logps_and_entropies_single(wrapper, inputs.copy(), batch)
            self.assertIsNone(ent)
            (lp[mask] * torch.arange(1, 8)).sum().backward()
            grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
            self.assertTrue(any(g.count_nonzero() for g in grads))
            return lp.detach(), grads

        expected, reference = evaluate()
        from training.locator_grpo.locator_train import install_action_logps

        install_action_logps(trainer, chunk_size=3)
        sizes = []
        handle = base.lm_head.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[-2]))
        self.addCleanup(handle.remove)
        with torch.no_grad():
            old, _ = trainer._get_per_token_logps_and_entropies_single(model, inputs, batch)
        self.assertEqual(sizes, [3, 3, 1])
        self.assertFalse(old.requires_grad)
        sizes.clear()
        actual, grads = evaluate()
        self.assertEqual(wrapper.calls, 2)
        self.assertLessEqual(max(sizes), 3)
        self.assertEqual(sum(sizes), 14)  # one forward plus one recomputation per action token
        self.assertEqual(actual.shape, mask.shape)
        self.assertEqual(int(actual[~mask].count_nonzero()), 0)
        torch.testing.assert_close(actual[mask], expected[mask])
        torch.testing.assert_close(old, actual)
        for grad, ref in zip(grads, reference, strict=True):
            torch.testing.assert_close(grad, ref)
        self.assertNotIn("logits_to_keep", inputs)
