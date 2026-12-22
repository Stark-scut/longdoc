from swift.rewards import ORM, orms
from training.docscope_grpo.reward import swift_reward


class DocScopeNumeric(ORM):
    def __call__(self, completions, solution, **kwargs):
        return [swift_reward(output, ref) for output, ref in zip(completions, solution, strict=True)]


orms["docscope_numeric"] = DocScopeNumeric


class DocScopeQuantity(ORM):
    def __call__(self, completions, solution, **kwargs):
        from training.docscope_grpo.quantity_reward import quantity_reward
        return [quantity_reward(output, ref) for output, ref in zip(completions, solution, strict=True)]


orms["docscope_quantity_v2"] = DocScopeQuantity
