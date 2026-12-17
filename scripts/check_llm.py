#!/usr/bin/env python3
"""Check the LLM settings with one tiny request (costs a few tokens).

  python scripts/check_llm.py
  python scripts/check_llm.py --backend anthropic --model claude-haiku-5-5

It shows what the program actually sees (backend, model, base URL, a masked key),
warns about common mistakes, then sends "Reply with OK".
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sensef.envfile import load_env                    # noqa: E402
from sensef.llm import LLMClient, clean_key, mask    # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    a = p.parse_args(argv)

    loaded = load_env()
    if loaded:
        print(f"Read {', '.join(sorted(loaded))} from {sorted(set(loaded.values()))[0]}")
    else:
        print("No .env file found (looked in the project folder and the current folder); using the terminal's variables.")
    print("Settings the program sees:")
    for name in ("SENSEF_BACKEND", "SENSEF_MODEL", "SENSEF_BASE_URL"):
        print(f"  {name} = {os.environ.get(name) or '(not set)'}")
    for name in ("SENSEF_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        raw = os.environ.get(name)
        note = ""
        if raw and raw != raw.strip():
            note = "  <- has spaces or a line break at the ends (removed automatically)"
        if raw and raw.strip()[:1] in "\"'":
            note = "  <- wrapped in quotes (removed automatically)"
        print(f"  {name} = {mask(clean_key(raw))}{note}")

    try:
        c = LLMClient(backend=a.backend, model=a.model, base_url=a.base_url, cache_dir=None, retries=2,
                      max_tokens=20)
    except ValueError as e:
        print(f"\nSettings problem: {e}")
        return 1
    print(f"\nUsing: backend={c.backend}  model={c.model}  base_url={c.base_url or '(default)'}  key={mask(c.api_key)}")
    k = c.api_key or ""
    if c.backend == "anthropic" and k and not k.startswith("sk-ant-api"):
        if k.startswith("sk-ant-oat"):
            print("WARNING: this looks like a Claude login (OAuth) token, not an API key. "
                  "Create an API key in the Claude Console.")
        else:
            print("WARNING: Anthropic API keys start with 'sk-ant-api'. This key may belong to another provider "
                  "(then use --backend openai with that provider's base URL).")
    if c.backend == "anthropic" and c.base_url and c.base_url.rstrip("/").endswith("/v1"):
        print("WARNING: with --backend anthropic leave SENSEF_BASE_URL unset (the SDK adds /v1 itself).")
    try:
        text = c.complete("Reply with the single word OK.", [{"role": "user", "content": "Reply with OK."}],
                          tag="check")
    except Exception as e:
        print(f"\nFAILED:\n{e}")
        return 1
    print(f"\nSUCCESS. The model replied: {text.strip()!r}")
    print(f"Tokens: {c.usage['prompt_tokens']} in, {c.usage['completion_tokens']} out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
