"""Launch wrapper: registers the idiom environment, then runs Halo's stock Async GRPO script.

Usage (inside the Halo image, from the repo root, with this folder on PYTHONPATH):
  PYTHONPATH=idiom_rl_project torchrun --nproc_per_node=1 idiom_rl_project/idiom_rl/train_env_grpo.py \
      idiom_rl_project/configs/grpo_env_qwen3_4b_idiom.yaml
Pattern from agent-docs/training-methods/async-grpo/environments/custom.md#register-it.
"""

import idiom_rl.env  # noqa: F401  registers "idiom_translation"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
