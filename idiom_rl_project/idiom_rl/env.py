"""Halo environment for single-turn German->English idiom translation (Async GRPO with Environments).

DRAFT, not yet run against Halo. Written against the competition branch's
agent-docs/training-methods/async-grpo/environments/custom.md and halo/environments/environment_base.py.

One episode = one German sentence with an idiom. The policy answers once; `_grade_episode` scores the answer
with idiom_rl.reward.grade (rule gates x chrF x literal penalty). The `judge` term in the config adds a
meaning score from an LLM judge that reads the reference (`_scoring_reference`) and the answer (`_final_answer`).
"""

from __future__ import annotations

from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import CONTEXT_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from idiom_rl.env_prompt import SYSTEM_PROMPT
from idiom_rl.reward import Item, grade



class IdiomTranslationEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 2            # one answer; the second turn exists only for a length-cut or empty-turn retry
    requires_answer = True           # the grade reads context["answer"] (the reference translation)
    LENGTH_CUTOFF_NUDGE = "Your reply was cut off. Reply with the English translation only, on one line."
    EMPTY_TURN_NUDGE = "Reply with the English translation of the German sentence, on one line."
    system_prompt = SYSTEM_PROMPT

    def __init__(self, system_prompt: str | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        if system_prompt:
            self.system_prompt = system_prompt

    def _reset_single(self, prompt, context=None):
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt)

    def _assistant_turns(self, trajectory) -> int:
        return sum(m.role == "assistant" for m in trajectory.messages)

    def _step_single(self, trajectory, action, context=None):
        ctx = context or {}
        last_turn = self._assistant_turns(trajectory) >= self.max_turns
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not (action or "").strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)
        trajectory.info["completed"] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _item(self, trajectory) -> Item | None:
        context = trajectory.info.get(CONTEXT_KEY) or {}
        answer = context.get("answer")
        if not answer:
            return None
        prompt = next((m.content for m in trajectory.messages if m.role == "user"), "")
        return Item.from_context(prompt, answer, context)

    def _final_answer(self, trajectory):
        msg = next((m for m in reversed(trajectory.messages) if m.role == "assistant"), None)
        return None if msg is None else str(msg.content).strip()

    def _scoring_reference(self, trajectory):
        item = self._item(trajectory)
        return None if item is None else item.reference

    def _grade_episode(self, trajectory, context=None):
        item = self._item(trajectory)
        if item is None:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = "row has no reference translation"
            return EpisodeGrade(0.0)
        g = grade(self._final_answer(trajectory) or "", item)
        trajectory.info["reward_gates"] = g.gates      # saved with the trajectory for the hacking audit
        trajectory.info["reward_chrf"] = g.chrf
        trajectory.info["reward_reasons"] = g.reasons
        return EpisodeGrade(g.objective)

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        metrics = dict(super().rollout_metrics(trajectory))
        gates = trajectory.info.get("reward_gates") or {}
        for name, ok in gates.items():
            metrics[f"outcome/gate_fail/{name}"] = 0.0 if ok else 1.0
        if "reward_chrf" in trajectory.info:
            metrics["outcome/chrf"] = float(trajectory.info["reward_chrf"])
            metrics["outcome/literal_hit"] = float("literal_keyword" in (trajectory.info.get("reward_reasons") or []))
        return metrics


register_environment("idiom_translation", lambda env_config: IdiomTranslationEnvironment(**env_config))
