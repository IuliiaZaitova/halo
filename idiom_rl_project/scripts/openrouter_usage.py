#!/usr/bin/env python3
"""Append a snapshot of this OpenRouter key's cumulative usage (USD) to logs/openrouter_usage.jsonl.
Take one before and one after a GRPO run: the difference is the judge spend (Halo's judge calls bypass idiom_rl.llm's
per-call log). The key itself is never printed."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

label = sys.argv[1] if len(sys.argv) > 1 else ""
req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
d = json.load(urllib.request.urlopen(req, timeout=30))["data"]
snap = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": label, "usage_usd": d.get("usage"), "limit": d.get("limit"),
        "limit_remaining": d.get("limit_remaining")}
p = Path("logs/openrouter_usage.jsonl")
p.parent.mkdir(exist_ok=True)
with p.open("a") as f:
    f.write(json.dumps(snap) + "\n")
print(json.dumps(snap))
