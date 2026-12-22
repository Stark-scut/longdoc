"""Optional CPU smoke test against the installed ms-swift package. No model is loaded."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def main():
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run this test with CUDA_VISIBLE_DEVICES=''")
    import torch
    from swift.rewards import orms
    from swift.rl_core.data import GRPOSample
    from swift.rl_core.grpo_algorithm import compute_rewards_per_func

    before = orms.copy()
    from training.mmprolong_grpo.plugin_v3 import MMProLongHybridV3
    from training.mmprolong_grpo.reward_v3.judge import Judge
    from training.mmprolong_grpo.tests.test_scoring import COUNT, answer
    from training.mmprolong_grpo.trainer import solution

    if orms != {**before, "mmprolong_hybrid_v3": MMProLongHybridV3}:
        raise AssertionError("unrelated registrations changed")
    env = solution(
        COUNT,
        data_version="fixture",
        variant="T1",
        pages=[1],
        input_sha="0" * 64,
        row_index=0,
        judge=Judge(),
    )
    samples = [
        GRPOSample(
            messages=[
                {
                    "role": "user",
                    "content": "Question: How many rows?page_index=1 full page image:<image>",
                },
                {"role": "assistant", "content": text},
            ],
            extra={"solution": env},
            request_id=f"test-{i}",
            finish_reason="stop",
        )
        for i, text in enumerate((answer("3"), answer("4"), answer(["3"]), "invalid"))
    ]
    with (
        TemporaryDirectory() as tmp,
        patch.dict(
            os.environ,
            {
                "MMPROLONG_REPORT": str(Path(tmp) / "mmprolong_grpo" / "cpu"),
                "MMPROLONG_JUDGE_ONLINE": "0",
                "MMPROLONG_STRUCTURE_DISCOUNT": "0.1",
            },
        ),
    ):
        result = compute_rewards_per_func(
            samples, [MMProLongHybridV3()], [None], torch.device("cpu")
        )
        torch.testing.assert_close(result, torch.tensor([[1.0], [0.0], [0.9], [-0.1]]))
        print("ms-swift CPU reward adapter passed", result.flatten().tolist())


if __name__ == "__main__":
    main()
