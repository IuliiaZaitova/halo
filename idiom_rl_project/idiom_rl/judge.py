"""Idiom-meaning judge: one prompt, one 4-label scheme, three backends.

  api       any OpenAI-compatible endpoint through idiom_rl.llm (OpenRouter, OpenAI, a local vLLM server); cost-logged
  local_hf  a small open-weights model run in-process with transformers (CPU ok, slow); needs no key
  local_vllm  a open-weights model run in-process with vLLM (GPU); this is what the keyless competition eval uses

Labels: figurative (equivalent English idiom, meaning kept) / paraphrase (meaning kept, plain words) /
literal (word for word, figurative meaning lost) / wrong (other meaning error, omission, not a translation).
Idiom-meaning accuracy (IMA) = share labelled figurative or paraphrase. Reward value: see REWARD_VALUE.
"""

from __future__ import annotations

import json
import re

LABELS = ("figurative", "literal", "paraphrase", "wrong")
REWARD_VALUE = {"figurative": 1.0, "paraphrase": 0.7, "literal": 0.0, "wrong": 0.0}
JUDGE_PROMPT = """You grade a German-to-English translation of a sentence that contains a German idiom.
German sentence: {src}
German idiom: {idiom}
Reference translation (one good option, not the only one): {ref}
Candidate translation: {hyp}

Label how the candidate handles the idiom, with exactly one of:
- figurative: renders it with an equivalent English idiom that keeps the meaning
- paraphrase: keeps the meaning in plain, non-idiomatic words
- literal: translates the idiom word for word, so the figurative meaning is lost
- wrong: any other meaning error, an omission, or not a translation of the sentence
Reply with JSON only: {{"label": "<one of the four>", "reason": "<one short sentence>"}}"""


def build_prompt(src: str, idiom: str, ref: str, hyp: str) -> str:
    return JUDGE_PROMPT.format(src=src, idiom=idiom, ref=ref, hyp=hyp)


def parse_label(text: str) -> tuple[str | None, str]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            lab = str(d.get("label", "")).strip().lower()
            return (lab if lab in LABELS else None), str(d.get("reason", ""))
        except ValueError:
            pass
    m = re.search(r'"?label"?\s*[:=]\s*"?(figurative|literal|paraphrase|wrong)', text or "", re.I)
    return (m.group(1).lower() if m else None), ""


class ApiJudge:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, purpose: str = "judge",
                 reasoning: str | None = "none", max_tokens: int = 120):
        self.model, self.base_url, self.api_key, self.purpose, self.reasoning = model, base_url, api_key, purpose, reasoning
        self.max_tokens = max_tokens

    def label(self, src: str, idiom: str, ref: str, hyp: str) -> tuple[str | None, str]:
        from idiom_rl import llm

        try:
            text = llm.chat([{"role": "user", "content": build_prompt(src, idiom, ref, hyp)}], model=self.model,
                            purpose=self.purpose, max_tokens=self.max_tokens, base_url=self.base_url, api_key=self.api_key,
                            reasoning=self.reasoning)
        except llm.BudgetExceeded:
            raise
        except Exception:  # noqa: BLE001 - an unreachable judge yields "no label", never a fake one
            return None, ""
        return parse_label(text)


class LocalHFJudge:
    """transformers, in-process. Greedy decoding, short output. CPU works for ~50 items; use a GPU box for more."""

    def __init__(self, model: str, max_new_tokens: int = 60):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
        self.lm.eval()
        self.max_new_tokens = max_new_tokens
        self.model = model

    def label(self, src: str, idiom: str, ref: str, hyp: str) -> tuple[str | None, str]:
        import torch

        msgs = [{"role": "user", "content": build_prompt(src, idiom, ref, hyp)}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = self.lm.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return parse_label(self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))


class LocalVllmJudge:
    """vLLM offline engine; batch interface. Used by scripts/eval.py when no judge endpoint is given (keyless)."""

    def __init__(self, model: str, max_model_len: int = 2048, gpu_memory_utilization: float = 0.92):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization, seed=0)
        self.params = SamplingParams(temperature=0.0, max_tokens=120)
        self.model = model

    def label_many(self, rows: list[tuple[str, str, str, str]]) -> list[tuple[str | None, str]]:
        msgs = [[{"role": "user", "content": build_prompt(*r)}] for r in rows]
        return [parse_label(o.outputs[0].text) for o in self.llm.chat(msgs, self.params)]


def reward_from_label(label: str | None) -> float | None:
    return None if label is None else REWARD_VALUE[label]
