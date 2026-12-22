"""ms-swift --external_plugins entry point for the structured dataset only."""

from swift.rewards import ORM, orms

from training.docscope_grpo.structured_judge import rewards


class DocScopeHybridV2(ORM):
    def __call__(self, completions, solution, trainer_state=None, **kwargs):
        return rewards(completions, solution, trainer_state)


orms["docscope_hybrid_v2"] = DocScopeHybridV2
