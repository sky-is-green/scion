#!/usr/bin/env python3
"""Build 100 fresh multi-step tool tasks for qwen4-hard-v1.

Five deterministic environments, 20 tasks each:
  calendar, files, api, approval, tabular

Every task includes the tool schemas, initial state, a natural-language rule,
the expected final state and a reference call sequence. The builder replays
every demo against the frozen env code before writing the item, so a task is
only frozen if its demo actually reaches the expected state.

Usage:
  python3 "qwen 4/eval/build_tools.py"
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "graders"))
from tool_envs import make_env  # noqa: E402

OUT = Path(__file__).resolve().parent / "qwen4-hard-v1" / "tools.jsonl"
DEMOS = Path(__file__).resolve().parent / "qwen4-hard-v1" / "tools_demos.jsonl"


def f(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required},
    }}


S = {"type": "string"}
I = {"type": "integer"}


def schemas(env):
    if env == "calendar":
        return [
            f("calendar_list", "List events on a day.", {"day": S}, ["day"]),
            f("calendar_schedule", "Schedule a new event; fails on overlap.",
              {"day": S, "start": I, "end": I, "title": S}, ["day", "start", "end", "title"]),
            f("calendar_cancel", "Cancel an event by id.", {"id": S}, ["id"]),
            f("calendar_move", "Move an event; fails on overlap.",
              {"id": S, "day": S, "start": I, "end": I}, ["id", "day", "start", "end"]),
        ]
    if env == "files":
        return [
            f("fs_list", "List a directory.", {"path": S}, ["path"]),
            f("fs_read", "Read a file.", {"path": S}, ["path"]),
            f("fs_write", "Write a file (parent must exist).", {"path": S, "content": S}, ["path", "content"]),
            f("fs_move", "Move a file (destination dir must exist).", {"src": S, "dst": S}, ["src", "dst"]),
            f("fs_delete", "Delete a file.", {"path": S}, ["path"]),
            f("fs_mkdir", "Create a directory (parent must exist).", {"path": S}, ["path"]),
        ]
    if env == "api":
        return [
            f("api_list", "List records, optionally by status.", {"status": S}, []),
            f("api_get", "Get one record.", {"id": I}, ["id"]),
            f("api_create", "Create a record.",
              {"name": S, "owner": S, "value": I, "status": S}, ["name", "owner", "value", "status"]),
            f("api_update", "Update fields on one record.", {"id": I, "fields": {"type": "object"}}, ["id", "fields"]),
            f("api_delete", "Delete one record.", {"id": I}, ["id"]),
        ]
    if env == "approval":
        return [
            f("approval_list", "List requests, optionally by status.", {"status": S}, []),
            f("approval_get", "Get one request.", {"id": S}, ["id"]),
            f("approval_approve", "Approve a request.", {"id": S, "note": S}, ["id", "note"]),
            f("approval_reject", "Reject a request.", {"id": S, "reason": S}, ["id", "reason"]),
            f("approval_escalate", "Escalate a request.", {"id": S, "to": S}, ["id", "to"]),
        ]
    if env == "tabular":
        return [
            f("table_select", "Read rows, optionally selected columns.", {"columns": {"type": "array", "items": S}}, []),
            f("table_filter", "Filter rows.", {"column": S, "op": S, "value": {}}, ["column", "op", "value"]),
            f("table_update", "Update rows matching a condition.",
              {"column": S, "value": {}, "where_column": S, "where_op": S, "where_value": {}},
              ["column", "value", "where_column", "where_op", "where_value"]),
            f("table_insert", "Insert a row.", {"row": {"type": "object"}}, ["row"]),
            f("table_delete", "Delete rows matching a condition.",
              {"where_column": S, "where_op": S, "where_value": {}}, ["where_column", "where_op", "where_value"]),
            f("table_aggregate", "Aggregate a column by a group column.",
              {"group_by": S, "column": S, "op": S}, ["group_by", "column", "op"]),
        ]
    raise KeyError(env)


def demo_reaches(env_name, init, demo, expected):
    env = make_env(env_name, init)
    for call in demo:
        env.call(call["name"], call["args"])
    return env.check(expected)


# ---------------------------------------------------------------- calendar --
def gen_calendar():
    tasks = []
    for i in range(20):
        rng = random.Random(4100 + i)
        day = "2025-06-%02d" % (2 + i)
        busy = []
        t = 8 * 60 + rng.choice([0, 15, 30])
        for _ in range(4):
            dur = rng.choice([30, 45, 60, 90])
            busy.append((t, t + dur))
            t += dur + rng.choice([15, 30, 45, 60])
        existing = [{"id": "E%d" % (j + 1), "day": day, "start": s, "end": e,
                     "title": ["Standup", "Review", "Sync", "Dentist", "1:1"][j % 5]}
                    for j, (s, e) in enumerate(busy)]

        def earliest(start_floor, dur, extra_busy):
            t = max(9 * 60, start_floor)
            for s, e in sorted(extra_busy + busy):
                if t + dur <= s:
                    return t
                t = max(t, e)
            return t

        p = earliest(9 * 60, 60, [])
        r = earliest(p + 60, 30, [(p, p + 60)])
        demo = [
            {"name": "calendar_schedule", "args": {"day": day, "start": p, "end": p + 60, "title": "Planning"}},
            {"name": "calendar_schedule", "args": {"day": day, "start": r, "end": r + 30, "title": "Retro"}},
        ]
        expected = sorted([[e["day"], e["start"], e["end"], e["title"]] for e in existing] +
                          [[day, p, p + 60, "Planning"], [day, r, r + 30, "Retro"]])
        prompt = (f"On {day}, schedule Planning (60 minutes) and Retro (30 minutes). "
                  f"Use the earliest free slots at or after 09:00, Planning before Retro, "
                  f"and do not move or cancel existing events. Use the calendar tools.")
        tasks.append(("calendar", prompt, {"events": existing}, expected, demo))
    return tasks


# ------------------------------------------------------------------- files --
def gen_files():
    tasks = []
    for i in range(20):
        ext = [".log", ".csv"][i % 2]
        target = ["/archive", "/data"][i % 2]
        base = f"batch{i:02d}"
        files = {
            f"/inbox/{base}_a{ext}": f"alpha {i}\n",
            f"/inbox/{base}_b{ext}": f"beta {i}\n",
            f"/inbox/{base}_c.txt": f"keep {i}\n",
            f"/inbox/{base}_d.tmp": "scratch",
            f"{target}/keep{ext}": "old\n",
        }
        dirs = ["/", "/inbox", "/archive", "/tmp"]
        demo = []
        if target == "/data":
            dirs.append("/data")
            demo.append({"name": "fs_mkdir", "args": {"path": "/data"}})
        moved = [f"{target}/{base}_a{ext}.bak", f"{target}/{base}_b{ext}.bak"]
        demo += [
            {"name": "fs_move", "args": {"src": f"/inbox/{base}_a{ext}", "dst": moved[0]}},
            {"name": "fs_move", "args": {"src": f"/inbox/{base}_b{ext}", "dst": moved[1]}},
            {"name": "fs_delete", "args": {"path": f"/inbox/{base}_d.tmp"}},
        ]
        names = sorted([f"keep{ext}", f"{base}_a{ext}.bak", f"{base}_b{ext}.bak", "manifest.txt"])
        demo.append({"name": "fs_write", "args": {"path": f"{target}/manifest.txt",
                                                  "content": "\n".join(names) + "\n"}})
        expected = {
            f"/inbox/{base}_c.txt": f"keep {i}\n",
            f"{target}/keep{ext}": "old\n",
            moved[0]: f"alpha {i}\n",
            moved[1]: f"beta {i}\n",
            f"{target}/manifest.txt": "\n".join(names) + "\n",
        }
        prompt = (f"In the file system, move every {ext} file directly in /inbox to {target}, "
                  f"renaming each one by appending .bak. Delete every .tmp file in /inbox. "
                  f"Write {target}/manifest.txt with the sorted names of the files now in {target}, "
                  f"one per line and a trailing newline. Leave all other files unchanged."
                  + (f" Create {target} first if it does not exist." if target == "/data" else ""))
        tasks.append(("files", prompt, {"files": files, "dirs": dirs}, expected, demo))
    return tasks


# --------------------------------------------------------------------- api --
def gen_api():
    tasks = []
    for i in range(20):
        rng = random.Random(5200 + i)
        names = [f"svc-{chr(97+j)}" for j in range(6)]
        recs = {}
        for j, n in enumerate(names):
            recs[str(100 + j)] = {
                "name": n, "owner": "qa" if j in (1, 4) else "ops",
                "value": rng.choice([20, 40, 60, 80, 120, 160, 200]),
                "status": "stale" if j % 2 == 0 else "active",
            }
        threshold = rng.choice([50, 70, 90])
        stale_ids = [int(k) for k, r in recs.items() if r["status"] == "stale" and r["value"] < threshold]
        if not stale_ids:
            recs["100"]["status"] = "stale"; recs["100"]["value"] = 40
            stale_ids = [100]
        qa_ids = [int(k) for k, r in recs.items() if r["owner"] == "qa"]
        archived_sum = sum(recs[str(k)]["value"] for k in stale_ids)
        demo = []
        for k in stale_ids:
            demo.append({"name": "api_update", "args": {"id": k, "fields": {"status": "archived"}}})
        for k in qa_ids:
            demo.append({"name": "api_delete", "args": {"id": k}})
        summary = f"summary{i:02d}"
        demo.append({"name": "api_create", "args": {"name": summary, "owner": "ops",
                                                    "value": archived_sum, "status": "open"}})
        expected = {}
        for k, r in recs.items():
            if int(k) in qa_ids:
                continue
            rr = dict(r)
            if int(k) in stale_ids:
                rr["status"] = "archived"
            expected[rr["name"]] = {"owner": rr["owner"], "value": rr["value"], "status": rr["status"]}
        expected[summary] = {"owner": "ops", "value": archived_sum, "status": "open"}
        prompt = (f"Using the record API: set status to 'archived' for every record whose status is "
                  f"'stale' and whose value is less than {threshold}; delete every record owned by "
                  f"'qa'; then create a record named '{summary}' with owner 'ops', status 'open', "
                  f"and value equal to the sum of the values of the records you archived. "
                  f"Make no other changes.")
        tasks.append(("api", prompt, {"records": recs}, expected, demo))
    return tasks


# ---------------------------------------------------------------- approval --
def gen_approval():
    tasks = []
    for i in range(20):
        rng = random.Random(6300 + i)
        cats = ["travel", "software", "meal", "gift"]
        reqs = []
        for j in range(6):
            reqs.append({"id": f"A{j+1}", "requester": f"user{j+1}",
                         "amount": rng.choice([40, 75, 120, 180, 260, 480, 650, 900]),
                         "category": cats[j % 4], "status": "pending", "note": ""})
        travel = 400 + 100 * (i % 3)     # 400/500/600
        software = 150 + 50 * (i % 3)    # 150/200/250
        meal = 75
        demo, expected = [], {}
        for r in reqs:
            if r["category"] == "gift":
                demo.append({"name": "approval_reject", "args": {"id": r["id"], "reason": "gift policy"}})
                expected[r["id"]] = {"status": "rejected"}
            elif r["category"] == "travel":
                if r["amount"] <= travel:
                    demo.append({"name": "approval_approve", "args": {"id": r["id"], "note": "within travel cap"}})
                    expected[r["id"]] = {"status": "approved"}
                else:
                    demo.append({"name": "approval_escalate", "args": {"id": r["id"], "to": "finance"}})
                    expected[r["id"]] = {"status": "escalated"}
            elif r["category"] == "software":
                if r["amount"] <= software:
                    demo.append({"name": "approval_approve", "args": {"id": r["id"], "note": "within software cap"}})
                    expected[r["id"]] = {"status": "approved"}
                else:
                    demo.append({"name": "approval_escalate", "args": {"id": r["id"], "to": "finance"}})
                    expected[r["id"]] = {"status": "escalated"}
            else:  # meal
                if r["amount"] <= meal:
                    demo.append({"name": "approval_approve", "args": {"id": r["id"], "note": "within meal cap"}})
                    expected[r["id"]] = {"status": "approved"}
                else:
                    demo.append({"name": "approval_reject", "args": {"id": r["id"], "reason": "meal cap"}})
                    expected[r["id"]] = {"status": "rejected"}
        prompt = (f"Apply this approval policy to every pending request: all gift requests are rejected; "
                  f"travel is approved up to {travel}, otherwise escalated to 'finance'; software is "
                  f"approved up to {software}, otherwise escalated to 'finance'; meals are approved up "
                  f"to {meal}, otherwise rejected. Use the approval tools and leave no request pending.")
        tasks.append(("approval", prompt, {"requests": reqs}, expected, demo))
    return tasks


# ----------------------------------------------------------------- tabular --
def gen_tabular():
    tasks = []
    for i in range(20):
        rng = random.Random(7400 + i)
        rows = []
        for j in range(6):
            rows.append({"id": j + 1,
                         "region": ["north", "south", "east"][j % 3],
                         "amount": rng.choice([30, 60, 90, 120, 180, 240]),
                         "status": ["open", "void", "late", "open", "void", "open"][j]})
        threshold = rng.choice([50, 80, 100])
        new_region = ["north", "south", "east"][i % 3]
        new_amount = rng.choice([70, 110, 150])
        expected_rows = []
        nid = 7
        for r in rows:
            if r["status"] == "void":
                continue
            rr = dict(r)
            if rr["amount"] < threshold:
                rr["status"] = "late"
            expected_rows.append(rr)
        expected_rows.append({"id": nid, "region": new_region, "amount": new_amount, "status": "open"})
        demo = [
            {"name": "table_delete", "args": {"where_column": "status", "where_op": "=", "where_value": "void"}},
            {"name": "table_update", "args": {"column": "status", "value": "late",
                                              "where_column": "amount", "where_op": "<", "where_value": threshold}},
            {"name": "table_insert", "args": {"row": {"region": new_region, "amount": new_amount, "status": "open"}}},
        ]
        prompt = (f"Using the table tools: delete every row whose status is 'void'; set status to 'late' "
                  f"for every remaining row whose amount is less than {threshold}; insert a new row with "
                  f"region '{new_region}', amount {new_amount}, status 'open'. Change nothing else. "
                  f"The table is a single mutable table.")
        tasks.append(("tabular", prompt, {"rows": rows}, expected_rows, demo))
    return tasks


def main() -> int:
    all_tasks = gen_calendar() + gen_files() + gen_api() + gen_approval() + gen_tabular()
    if len(all_tasks) != 100:
        raise SystemExit(f"expected 100 tasks, got {len(all_tasks)}")
    items = []
    for n, (env, prompt, init, expected, demo) in enumerate(all_tasks, 1):
        if not demo_reaches(env, init, demo, expected):
            raise SystemExit(f"demo does not reach expected state for {env} task {n}")
        items.append({
            "id": f"tools:{env}:{n:02d}",
            "family": "tools", "env": env,
            "prompt": prompt,
            "tools": schemas(env),
            "init": init,
            "expected": expected,
            "grader": "graders/grade_tools.py",
            "cap": 16384,
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    with DEMOS.open("w") as fh:
        for it, demo in zip(items, [t[4] for t in all_tasks]):
            fh.write(json.dumps({"id": it["id"], "demo": demo}, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} tool tasks to {OUT} (demos in {DEMOS.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
