"""LLM client: OpenAI-compatible (DeepSeek, OpenRouter, Ollama, vLLM, ...) or Anthropic.

Every answer is cached on disk (key = backend, model, temperature, prompt and a
tag such as the seed), so a rerun of the same run costs nothing, while
different seeds still sample new answers. Every call is appended to a JSONL log.

Configuration: a .env file in the project folder (recommended; see .env.example), or
environment variables. CLI flags override both; .env overrides the terminal.
  SENSEF_BACKEND   openai | anthropic            (default openai)
  SENSEF_MODEL     model id, e.g. deepseek-v4.1-flash   (required)
  SENSEF_BASE_URL  OpenAI-compatible endpoint, e.g. https://api.deepseek.com
  SENSEF_API_KEY   API key (falls back to OPENAI_API_KEY / ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def clean_key(k):
    """Remove spaces, line breaks and quotes that often sneak in when a key is pasted."""
    if not k:
        return None
    k = str(k).strip().strip('"').strip("'").strip()
    return k or None


def mask(k):
    if not k:
        return "(none)"
    return f"{k[:10]}...{k[-4:]} (length {len(k)})"


def is_auth_error(e) -> bool:
    status = getattr(e, "status_code", None)
    msg = str(e).lower()
    return status in (401, 403) or any(w in msg for w in (
        "authentication_error", "invalid bearer", "invalid x-api-key", "invalid api key", "incorrect api key",
        "permission_error"))


def auth_help(client, e) -> str:
    return (f"The provider rejected the API key ({e}).\n"
            f"  backend={client.backend}  model={client.model}  base_url={client.base_url or '(default)'}  "
            f"key={mask(client.api_key)}\n"
            "Check:\n"
            "  1. The key is an API key from the provider's console (Anthropic: starts with sk-ant-api), "
            "not a login or subscription token.\n"
            "  2. It is set in the same terminal window you run from "
            "(PowerShell: $env:SENSEF_API_KEY=\"...\"   CMD: set SENSEF_API_KEY=... with no quotes).\n"
            "  3. Backend, base URL and key belong together (an OpenAI-compatible gateway key will not work "
            "with --backend anthropic, and the other way round).\n"
            "Test the settings with: python scripts/check_llm.py")


class LLMClient:
    def __init__(self, backend=None, model=None, base_url=None, api_key=None, temperature=0.7,
                 max_tokens=4000, cache_dir=".cache/llm", log_path=None, timeout=180, retries=5):
        from .envfile import load_env
        load_env()
        self.backend = (backend or os.environ.get("SENSEF_BACKEND") or "openai").lower()
        self.model = model or os.environ.get("SENSEF_MODEL")
        if not self.model:
            raise ValueError("No model set: pass --model or set SENSEF_MODEL")
        self.base_url = base_url or os.environ.get("SENSEF_BASE_URL") or (
            os.environ.get("OPENAI_BASE_URL") if self.backend == "openai" else None)
        fallback = "OPENAI_API_KEY" if self.backend == "openai" else "ANTHROPIC_API_KEY"
        self.api_key = clean_key(api_key or os.environ.get("SENSEF_API_KEY") or os.environ.get(fallback))
        local = bool(self.base_url) and any(h in self.base_url for h in ("localhost", "127.0.0.1"))
        if not self.api_key and not local:
            raise ValueError(f"No API key found: set SENSEF_API_KEY (or {fallback}) in the terminal you run from. "
                             "Check it with: python scripts/check_llm.py")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log_path = Path(log_path) if log_path else None
        self.timeout = timeout
        self.retries = retries
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0,
                      "truncated": 0, "error_messages": []}
        self._temps_used = set()
        self._client = None
        self._drop = set()       # request parameters the endpoint rejected

    # ------------------------------------------------------------------ public
    def complete(self, system: str, messages: list, tag: str = "") -> str:
        key = hashlib.sha256(json.dumps([self.backend, self.model, self.temperature, self.max_tokens, system,
                                         messages, tag], sort_keys=True).encode()).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            self.usage["cached"] += 1
            self.usage["truncated"] += int(bool(cached.get("truncated")))
            self._temps_used.add(cached.get("temperature_sent", "unknown (older cache entry)"))
            self._log(tag, system, messages, cached["text"], cached.get("usage", {}), True, 0.0)
            return cached["text"]
        t0 = time.time()
        last = None
        for attempt in range(self.retries):
            try:
                text, usage, truncated = self._call(system, messages)
                break
            except Exception as e:  # network errors, rate limits, 5xx
                last = e
                self.usage["errors"] += 1
                msg = f"{type(e).__name__}: {e}"[:200]
                if msg not in self.usage["error_messages"]:
                    self.usage["error_messages"].append(msg)
                if is_auth_error(e):          # a wrong key never fixes itself: stop at once
                    raise RuntimeError(auth_help(self, e)) from e
                if self._maybe_adapt(e):
                    continue
                time.sleep(min(60, 2 ** (attempt + 1)))
        else:
            raise RuntimeError(f"LLM call failed after {self.retries} attempts: {last}")
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.usage["truncated"] += int(truncated)
        sent_t = None if "temperature" in self._drop else self.temperature
        self._temps_used.add(sent_t if sent_t is not None else "provider default (parameter rejected)")
        self._cache_put(key, {"text": text, "usage": usage, "truncated": truncated, "temperature_sent": sent_t})
        self._log(tag, system, messages, text, usage, False, time.time() - t0)
        return text

    def settings(self) -> dict:
        """What was actually sent, for the paper (some SDK/model combinations reject temperature)."""
        used = list(self._temps_used)
        used = used[0] if len(used) == 1 else (sorted(map(str, used)) or "no answers yet")
        return {"backend": self.backend, "model": self.model, "base_url": self.base_url,
                "temperature_requested": self.temperature, "temperature_used": used, "max_tokens": self.max_tokens}

    # ------------------------------------------------------------------ backends
    def _get_client(self):
        if self._client is None:
            if self.backend == "openai":
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key or "EMPTY", base_url=self.base_url,
                                      timeout=self.timeout, max_retries=0)
            elif self.backend == "anthropic":
                import anthropic
                kw = {"api_key": self.api_key, "timeout": self.timeout, "max_retries": 0}
                if self.base_url:
                    kw["base_url"] = self.base_url
                self._client = anthropic.Anthropic(**kw)
            else:
                raise ValueError(f"unknown backend {self.backend}")
        return self._client

    def _call(self, system, messages):
        client = self._get_client()
        if self.backend == "openai":
            kw = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages}
            if "temperature" not in self._drop:
                kw["temperature"] = self.temperature
            if "max_tokens" in self._drop:
                kw["max_completion_tokens"] = self.max_tokens
            else:
                kw["max_tokens"] = self.max_tokens
            r = client.chat.completions.create(**kw)
            text = r.choices[0].message.content or ""
            u = getattr(r, "usage", None)
            usage = {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                     "completion_tokens": getattr(u, "completion_tokens", 0) or 0}
            return text, usage, r.choices[0].finish_reason == "length"
        kw = {"model": self.model, "system": system, "messages": messages, "max_tokens": self.max_tokens}
        if "temperature" not in self._drop:
            kw["temperature"] = self.temperature
        r = client.messages.create(**kw)
        text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        u = getattr(r, "usage", None)
        usage = {"prompt_tokens": getattr(u, "input_tokens", 0) or 0,
                 "completion_tokens": getattr(u, "output_tokens", 0) or 0}
        return text, usage, getattr(r, "stop_reason", None) == "max_tokens"

    def _maybe_adapt(self, e) -> bool:
        """Some endpoints reject temperature or max_tokens; drop/rename once and retry at once."""
        msg = str(e).lower()
        changed = False
        rejected = any(w in msg for w in ("unsupported", "not support", "unexpected keyword", "not allowed",
                                          "deprecated", "not permitted"))
        if "temperature" in msg and "temperature" not in self._drop and rejected:
            self._drop.add("temperature")
            changed = True
        if "max_tokens" in msg and "max_completion_tokens" in msg and "max_tokens" not in self._drop:
            self._drop.add("max_tokens")
            changed = True
        return changed

    # ------------------------------------------------------------------ cache + log
    def _cache_file(self, key):
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = self._cache_file(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def _cache_put(self, key, value):
        if not self.cache_dir:
            return
        p = self._cache_file(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        os.replace(tmp, p)

    def _log(self, tag, system, messages, text, usage, cached, latency):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, "model": self.model,
                                 "cached": cached, "latency_s": round(latency, 2), "usage": usage,
                                 "system": system, "messages": messages, "response": text}) + "\n")
