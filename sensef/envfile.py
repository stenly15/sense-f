"""Read LLM settings from a .env file, so they work in any terminal (IDE terminals, agents, new tabs).

Looked up in the project folder (next to README.md), then in the current folder.
Lines look like  SENSEF_API_KEY=sk-ant-api03-...  ; '#' starts a comment.
Values in .env win over variables set in the terminal.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOADED: dict = {}          # variable name -> file it came from


def load_env(paths=None) -> dict:
    for p in paths or [ROOT / ".env", Path.cwd() / ".env"]:
        p = Path(p)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():   # utf-8-sig: Notepad may add a BOM
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:]
            if line.lower().startswith("set "):
                line = line[4:]
            key, value = line.split("=", 1)
            key = key.strip().lstrip("$").replace("env:", "")
            value = value.strip().strip('"').strip("'").strip()
            if key:
                os.environ[key] = value
                LOADED[key] = str(p)
    return LOADED
