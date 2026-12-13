"""Tiny OpenAI-compatible chat client with a hard budget and a per-call cost log. Stdlib only.

Used by prepare_data.py (enrich / generate / check) and by the judge. Every call is appended to a JSONL cost log
(who/what/model/tokens/estimated USD); the run aborts before a call when the logged total would pass the budget.
The API key is read from the environment and never printed or logged.

Env (first match wins for the endpoint):
  LLM_BASE_URL / OPENAI_BASE_URL   explicit endpoint (local vLLM/Ollama, a mock server; local endpoints cost $0)
  OPENROUTER_API_KEY               -> https://openrouter.ai/api/v1  (model ids like openai/gpt-6-luna)
  OPENAI_API_KEY                   -> https://api.openai.com/v1     (model ids like gpt-6-luna)
  LLM_BUDGET_USD   hard stop for the cumulative logged cost (default 15)
  COST_LOG            path of the JSONL log (default logs/api_costs.jsonl)
  OPENAI_REASONING_EFFORT  optional; sent as reasoning_effort when set
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

# USD per 1M tokens (input, cached input, output). Source: developers.openai.com/api/docs/pricing, 4 Dec 2026.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    # OpenRouter list prices (4 Dec 2026); OpenRouter also returns usage.cost, which is preferred when present.
    "qwen/qwen3-30b-a3b-instruct-2507": (0.10, 0.10, 0.30),
    "qwen/qwen3-32b": (0.08, 0.08, 0.28),
    "deepseek/deepseek-v4.1-flash": (0.051, 0.051, 0.48),
    "anthropic/claude-haiku-5.5": (0.10, 0.10, 0.50),
    "mistralai/mistral-small-2603": (0.15, 0.15, 0.60),
}
DEFAULT_PRICE = (1.00, 0.10, 5.00)  # unknown model: assume terra-class so the budget guard stays conservative


def cost_log_path() -> Path:
    return Path(os.environ.get("COST_LOG", "logs/api_costs.jsonl"))


def logged_total() -> float:
    p = cost_log_path()
    if not p.exists():
        return 0.0
    return sum(json.loads(line).get("usd", 0.0) for line in p.read_text().splitlines() if line.strip())


def resolve_endpoint(base_url: str | None = None, api_key: str | None = None) -> tuple[str, str, str]:
    """-> (base_url, api_key, provider). provider is 'openrouter', 'openai' or 'local'."""
    explicit = base_url or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    if explicit:
        url = explicit.rstrip("/")
        key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        if "openrouter.ai" in url:
            return url, key or os.environ.get("OPENROUTER_API_KEY", ""), "openrouter"
        if "api.openai.com" in url:
            return url, key or os.environ.get("OPENAI_API_KEY", ""), "openai"
        return url, key, "local"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], "openrouter"
    return "https://api.openai.com/v1", os.environ.get("OPENAI_API_KEY", ""), "openai"


def estimate_usd(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    pin, pcache, pout = PRICES.get(model) or PRICES.get(model.split("/", 1)[-1], DEFAULT_PRICE)
    return ((prompt_tokens - cached_tokens) * pin + cached_tokens * pcache + completion_tokens * pout) / 1e6


def _log(entry: dict) -> None:
    p = cost_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class BudgetExceeded(RuntimeError):
    pass


def chat(messages, *, model: str, purpose: str, max_tokens: int = 600, json_mode: bool = True,
         base_url: str | None = None, api_key: str | None = None, timeout: int = 120,
         reasoning: str | None = "none") -> str:
    base_url, api_key, provider = resolve_endpoint(base_url, api_key)
    local = provider == "local"
    if not api_key and not local:
        raise RuntimeError("no API key: set OPENROUTER_API_KEY or OPENAI_API_KEY")
    budget = float(os.environ.get("LLM_BUDGET_USD", "15"))
    if logged_total() >= budget:
        raise BudgetExceeded(f"logged spend {logged_total():.4f} USD reached the budget {budget} USD")

    body: dict = {"model": model, "messages": messages, "max_completion_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    effort = os.environ.get("LLM_REASONING_EFFORT") or os.environ.get("OPENAI_REASONING_EFFORT") or reasoning
    if effort:
        body["reasoning_effort"] = effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    dropped: list[str] = []
    for attempt in range(6):
        req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            # An unsupported parameter (e.g. response_format, reasoning_effort, max_completion_tokens): drop and retry.
            bad = next((k for k in list(body) if k not in ("model", "messages") and k in detail), None)
            if exc.code == 400 and bad:
                dropped.append(bad)
                if bad == "max_completion_tokens":
                    body["max_tokens"] = body.pop("max_completion_tokens")
                else:
                    body.pop(bad)
                continue
            if exc.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {exc.code} from {base_url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError("chat failed after retries")

    usage = data.get("usage") or {}
    pt, ct = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    usd = 0.0 if local else float(usage.get("cost") or estimate_usd(model, pt, ct, cached))
    _log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "purpose": purpose, "model": model,
          "endpoint": provider if not local else base_url, "prompt_tokens": pt, "completion_tokens": ct,
          "cached_tokens": cached, "usd": round(usd, 6), "dropped_params": dropped})
    return (data["choices"][0]["message"].get("content") or "").strip()


def parse_json(text: str):
    import re

    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))
