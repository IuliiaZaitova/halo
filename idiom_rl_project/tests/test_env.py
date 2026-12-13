"""CPU test of the Halo environment, in the shape of Halo's tests/cpu/environments tests.
Skipped unless Halo is importable (run inside the Halo image, or with the Halo checkout on PYTHONPATH)."""

import pytest

halo = pytest.importorskip("halo.environments.registry")

import idiom_rl.env  # noqa: E402,F401  registers "idiom_translation"
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402

ROW = {
    "answer": "My colleague is really blind to what's in front of him; he didn't see the mistake.",
    "source": "Mein Kollege hat wirklich Tomaten auf den Augen, er hat den Fehler nicht gesehen.",
    "idiom": "Tomaten auf den Augen haben",
    "literal_keywords": '["tomatoes", "eyes"]',
}
PROMPT = "Translate into English:\n" + ROW["source"]


def _run(answer: str) -> float:
    env = build_environment("idiom_translation", EnvironmentConfig(environment_type="idiom_translation").to_env_config())
    ids, _ = env.reset([PROMPT], [dict(ROW)])
    step = env.step(ids, [answer], [{}])[0]
    assert step.done
    env.settle(ids)
    return step.trajectory.total_reward


def test_idiomatic_beats_literal():
    good = _run("My colleague is completely blind to what's right in front of him; he didn't notice the mistake.")
    literal = _run("My colleague really has tomatoes on his eyes, he did not see the mistake.")
    assert good > literal
    assert 0.0 <= literal < good <= 1.0


def test_meta_text_scores_zero():
    assert _run("Translation: My colleague is blind to it. (Note: idiom)") == 0.0
