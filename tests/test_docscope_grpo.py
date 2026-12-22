import unittest
from pathlib import Path
from training.docscope_grpo.reward import reward, number, swift_reward
from training.docscope_grpo.train import arguments


class Pilot(unittest.TestCase):
    def test_number(self):
        self.assertEqual(number("1,234.50"), number("1234.5"))
        self.assertEqual(number("−15％"), number("-15%"))
        self.assertNotEqual(number("0.15"), number("15%"))
        for value in ["1,2", "NaN", "15 or 16", "15, 16", "0.01.2", "1e99", "", 3]:
            self.assertIsNone(number(value))

    def test_reward(self):
        good = '{"analysis":"calculation","status":"answerable","answer":"42"}'
        self.assertEqual(reward(good, "42.0"),1.)
        self.assertEqual(reward(good, "41"),0.)
        self.assertEqual(reward(good,"42%"),0.)
        self.assertEqual(reward('{"analysis":"need totals","status":"insufficient","missing":["totals"]}',"42"),0.)
        for bad in [good+good,good[:-1],good.replace('"42"','42'),good[:-1]+',"answer":"42"}',
                    good.replace('"42"','""'), '42', '[]', 'null', 'NaN']:
            self.assertEqual(reward(bad,"42"),-.1)
        with self.assertRaises(ValueError):
            reward(good, "a name")

    def test_swift_non_thinking_prefix(self):
        prefix = "<think>\n\n</think>\n\n"
        good = '{"analysis":"four regions","status":"answerable","answer":"4"}'
        self.assertEqual(swift_reward(prefix + good, "4"), 1.)
        self.assertEqual(swift_reward(good, "4"), 1.)
        self.assertEqual(swift_reward(prefix + good, "6"), 0.)
        self.assertEqual(reward(prefix + good, "4"), -.1)
        for extra in (prefix, "Based on the page ", "<think>reasoning</think>", "```json\n"):
            self.assertEqual(swift_reward(prefix + extra + good, "4"), -.1)
        self.assertEqual(swift_reward(prefix + good + good, "4"), -.1)

    def test_training_arguments(self):
        for mode, gpus in [('lora',1), ('full',4)]:
            flags = arguments(mode,3,Path('example'))
            def arg(key):
                return flags[flags.index('--'+key)+1]
            self.assertEqual(arg("tuner_type"),mode)
            self.assertEqual(int(arg("gradient_accumulation_steps"))*gpus,int(arg("num_generations")))
            self.assertEqual(arg("freeze_vit"),"true" if mode=='lora' else "false")
            self.assertEqual(arg("freeze_aligner"),arg("freeze_vit"))
            self.assertNotIn("validation",arg("dataset"))
            self.assertNotIn("--adapters",flags)
            self.assertEqual("--fsdp" in flags, mode == 'full')

    def test_matched_budget(self):
        for mode in ['lora', 'full']:
            flags = arguments(mode, 32, Path('out'), fixed_data=Path('fixed.jsonl'))
            self.assertEqual(flags[flags.index('--dataset')+1], 'fixed.jsonl')
            for key in ['--dynamic_sample', '--dataset_shuffle', '--train_dataloader_shuffle']:
                self.assertEqual(flags[flags.index(key)+1], 'false')
            default = arguments(mode, 3, Path('out'))
            self.assertEqual(default[default.index('--dynamic_sample')+1], 'true')

    def test_full_pass_keeps_paired_variants_and_order(self):
        from training.docscope_grpo.benchmark import select_prompts
        rows = [(i, dict(state=state, doc_id=doc)) for i, (state, doc) in
                enumerate([('T2', 'a'), ('T1', 'a'), ('T2', 'b'), ('T1', 'b')])]
        self.assertEqual(select_prompts(rows, 4), rows)
        self.assertEqual(select_prompts(rows, 2), [rows[1], rows[2]])
        with self.assertRaises(ValueError):
            select_prompts(rows, 5)

    def test_benchmark_stats(self):
        from tempfile import TemporaryDirectory
        from training.docscope_grpo.benchmark import summarize, prompts, jsonl, atomic
        with TemporaryDirectory() as temp:
            root = Path(temp)
            mode = root/'full'
            history = [dict(grad_norm=0, reward_std=0, step_time=15, **{'completions/mean_length': 20}),
                       dict(grad_norm=1, reward_std=0.5, step_time=10, **{'completions/mean_length': 10})]
            atomic(mode/'checkpoint-2/trainer_state.json', dict(log_history=history))
            jsonl(mode/'logging.jsonl', [dict(train_runtime=25)])
            jsonl(mode/'completions.jsonl', [dict(step=[i]*4, prompt=[str(i)]*4) for i in [1,2,2]])
            samples = [dict(gpu={i:[100+i, 50] for i in range(4)}, pss=3)]
            plan = dict(steps=2, devices=dict(full=list(range(4))))
            result = summarize(root, 'full', plan, 90, samples, 0)
            self.assertEqual(len(prompts(mode)), 2)
            self.assertEqual(result['gpu_hours'], .1)
            self.assertEqual(result['nonzero_grad_steps'], 1)
            self.assertEqual(result['sampled_peak_mib'][3], 103)
            self.assertEqual(result['train_s'], 25)
