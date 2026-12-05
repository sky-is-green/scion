#!/usr/bin/env python3
"""Frozen tool-task grader for qwen4-hard-v1.

The item carries `env`, `init` and `expected`. The harness collects the
model's tool calls in order and passes them here. Calls are applied to a fresh
mock environment; the final canonical state must equal `expected`.

A response that stops early, calls an unknown tool, or makes an illegal call
is graded incorrect (the first error is recorded).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_envs import EnvError, make_env  # noqa: E402


def grade(item: dict, calls: list[dict]) -> dict:
    env = make_env(item["env"], item["init"])
    for i, call in enumerate(calls):
        try:
            env.call(call["name"], call.get("args") or {})
        except EnvError as e:
            return {"id": item["id"], "correct": False,
                    "error": f"call {i} {call.get('name')}: {e}"}
        except Exception as e:  # malformed args from the model
            return {"id": item["id"], "correct": False,
                    "error": f"call {i} {call.get('name')}: {type(e).__name__}: {e}"}
    ok = env.check(item["expected"])
    return {"id": item["id"], "correct": bool(ok), "calls": len(calls)}


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: grade_tools.py tools.jsonl calls.json", file=sys.stderr)
        return 2
    items = [json.loads(l) for l in Path(sys.argv[1]).open()]
    calls = json.loads(Path(sys.argv[2]).read_text())
    import os
    iid = os.environ.get("QWEN4_ITEM_ID")
    item = next((it for it in items if it["id"] == iid), items[0])
    print(json.dumps(grade(item, calls)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
