"""ms-swift external plugin, independent of every existing Reward registration."""

from swift.rewards import ORM, orms

from training.mmprolong_grpo.trainer import rewards


class MMProLongHybridV3(ORM):
    def __call__(self, completions, solution, trainer_state=None, **kwargs):
        import torch.distributed as dist

        return rewards(completions, solution, trainer_state, kwargs, dist)


orms["mmprolong_hybrid_v3"] = MMProLongHybridV3
