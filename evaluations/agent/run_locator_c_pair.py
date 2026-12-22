"""Full 859-question experiment C with two Reasoner output limits and a shared retriever."""
import os
import sys

from . import run_locator_ab


VARIANTS = {
    f"C{limit}": ("--late-store-round", "--locator-prompt", "locator_v2.txt",
                  "--reasoner-max-tokens", str(limit))
    for limit in (8192, 3072)
}


def main():
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "600")
    os.environ["AGENT_REQUIRE_IDLE"] = "1"
    return run_locator_ab.main(variants=VARIANTS, default_gpus=("2,3", "4,5"),
                               base_port=18200, description=__doc__)


if __name__ == "__main__":
    sys.exit(main())
