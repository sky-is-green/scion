#!/usr/bin/env python3
"""Deterministic mock environments for the qwen4-hard-v1 tools confirm set.

Each environment takes an `init` state and exposes a `call(name, args)` that
mutates state and returns a JSON-serializable result. `canonical()` returns the
part of the final state the grader compares. Every generated task ships a
`demo` call sequence; the builder replays it and asserts canonical() equals
`expected`, so a task is never frozen without a working solution.

Stdlib only. No network, no clock, no randomness inside a call.
"""

from __future__ import annotations

import copy


class EnvError(Exception):
    pass


def _norm_day(day: str) -> str:
    if len(day) != 10 or day[4] != "-" or day[7] != "-":
        raise EnvError("day must be YYYY-MM-DD")
    return day


class CalendarEnv:
    def __init__(self, init):
        self.events = copy.deepcopy(init["events"])
        self.next_id = max([int(e["id"][1:]) for e in self.events] or [0]) + 1

    def call(self, name, args):
        if name == "calendar_list":
            day = _norm_day(args["day"])
            return sorted([e for e in self.events if e["day"] == day],
                          key=lambda e: (e["start"], e["end"]))
        if name == "calendar_schedule":
            day = _norm_day(args["day"])
            start, end = int(args["start"]), int(args["end"])
            if not (0 <= start < end <= 1440):
                raise EnvError("invalid time range")
            for e in self.events:
                if e["day"] == day and start < e["end"] and e["start"] < end:
                    raise EnvError("slot overlaps event " + e["id"])
            eid = "E%d" % self.next_id
            self.next_id += 1
            self.events.append({"id": eid, "day": day, "start": start,
                                "end": end, "title": str(args["title"])})
            return {"id": eid}
        if name == "calendar_cancel":
            eid = str(args["id"])
            for i, e in enumerate(self.events):
                if e["id"] == eid:
                    del self.events[i]
                    return {"ok": True}
            raise EnvError("unknown event " + eid)
        if name == "calendar_move":
            eid = str(args["id"])
            day = _norm_day(args["day"])
            start, end = int(args["start"]), int(args["end"])
            ev = next((e for e in self.events if e["id"] == eid), None)
            if ev is None:
                raise EnvError("unknown event " + eid)
            for e in self.events:
                if e is not ev and e["day"] == day and start < e["end"] and e["start"] < end:
                    raise EnvError("slot overlaps event " + e["id"])
            ev.update({"day": day, "start": start, "end": end})
            return {"ok": True}
        raise EnvError("unknown tool " + name)

    def canonical(self):
        return sorted([[e["day"], e["start"], e["end"], e["title"]]
                       for e in self.events])

    def check(self, expected):
        return self.canonical() == sorted(expected)


class FilesEnv:
    def __init__(self, init):
        self.files = copy.deepcopy(init["files"])
        self.dirs = set(init["dirs"])

    def _abs(self, p):
        if not p.startswith("/") or ".." in p.split("/"):
            raise EnvError("path must be absolute without ..")
        return p

    def call(self, name, args):
        if name == "fs_list":
            p = self._abs(args["path"]).rstrip("/") or "/"
            pref = p + "/" if p != "/" else "/"
            out = []
            for d in self.dirs:
                if d.startswith(pref) and "/" not in d[len(pref):]:
                    out.append({"name": d[len(pref):], "type": "dir"})
            for f in self.files:
                if f.startswith(pref) and "/" not in f[len(pref):]:
                    out.append({"name": f[len(pref):], "type": "file"})
            return sorted(out, key=lambda x: (x["type"], x["name"]))
        if name == "fs_read":
            p = self._abs(args["path"])
            if p not in self.files:
                raise EnvError("no such file " + p)
            return {"content": self.files[p]}
        if name == "fs_write":
            p = self._abs(args["path"])
            if p not in self.files and p.rsplit("/", 1)[0] not in self.dirs:
                raise EnvError("parent directory missing")
            self.files[p] = str(args["content"])
            return {"ok": True}
        if name == "fs_move":
            src, dst = self._abs(args["src"]), self._abs(args["dst"])
            if src not in self.files:
                raise EnvError("no such file " + src)
            if dst.rsplit("/", 1)[0] not in self.dirs:
                raise EnvError("destination directory missing")
            self.files[dst] = self.files.pop(src)
            return {"ok": True}
        if name == "fs_delete":
            p = self._abs(args["path"])
            if p not in self.files:
                raise EnvError("no such file " + p)
            del self.files[p]
            return {"ok": True}
        if name == "fs_mkdir":
            p = self._abs(args["path"]).rstrip("/")
            parent = p.rsplit("/", 1)[0] or "/"
            if parent not in self.dirs:
                raise EnvError("parent directory missing")
            self.dirs.add(p)
            return {"ok": True}
        raise EnvError("unknown tool " + name)

    def canonical(self):
        return {k: self.files[k] for k in sorted(self.files)}

    def check(self, expected):
        return self.canonical() == expected


class ApiEnv:
    def __init__(self, init):
        self.records = {int(k): copy.deepcopy(v) for k, v in init["records"].items()}
        self.next_id = max(self.records or [0]) + 1

    def call(self, name, args):
        if name == "api_list":
            status = args.get("status")
            rows = [dict(id=i, **r) for i, r in self.records.items()
                    if status is None or r["status"] == status]
            return sorted(rows, key=lambda r: r["id"])
        if name == "api_get":
            i = int(args["id"])
            if i not in self.records:
                raise EnvError("unknown record")
            return dict(id=i, **self.records[i])
        if name == "api_create":
            i = self.next_id
            self.next_id += 1
            self.records[i] = {"name": str(args["name"]), "owner": str(args["owner"]),
                               "value": int(args["value"]), "status": str(args["status"])}
            return {"id": i}
        if name == "api_update":
            i = int(args["id"])
            if i not in self.records:
                raise EnvError("unknown record")
            for k, v in args["fields"].items():
                if k not in self.records[i]:
                    raise EnvError("unknown field " + k)
                self.records[i][k] = v
            return {"ok": True}
        if name == "api_delete":
            i = int(args["id"])
            if i not in self.records:
                raise EnvError("unknown record")
            del self.records[i]
            return {"ok": True}
        raise EnvError("unknown tool " + name)

    def canonical(self):
        return {r["name"]: {"owner": r["owner"], "value": r["value"], "status": r["status"]}
                for r in self.records.values()}

    def check(self, expected):
        return self.canonical() == expected


class ApprovalEnv:
    def __init__(self, init):
        self.requests = {r["id"]: copy.deepcopy(r) for r in init["requests"]}

    def call(self, name, args):
        if name == "approval_list":
            status = args.get("status")
            return sorted([dict(r) for r in self.requests.values()
                           if status is None or r["status"] == status],
                          key=lambda r: r["id"])
        if name == "approval_get":
            rid = str(args["id"])
            if rid not in self.requests:
                raise EnvError("unknown request")
            return dict(self.requests[rid])
        if name in ("approval_approve", "approval_reject", "approval_escalate"):
            rid = str(args["id"])
            if rid not in self.requests:
                raise EnvError("unknown request")
            r = self.requests[rid]
            if name == "approval_approve":
                r["status"] = "approved"
                r["note"] = str(args.get("note", ""))
            elif name == "approval_reject":
                r["status"] = "rejected"
                r["note"] = str(args.get("reason", ""))
            else:
                r["status"] = "escalated"
                r["note"] = "to:" + str(args["to"])
            return {"ok": True}
        raise EnvError("unknown tool " + name)

    def canonical(self):
        return {rid: {"status": r["status"]} for rid, r in self.requests.items()}

    def check(self, expected):
        return self.canonical() == expected


class TableEnv:
    def __init__(self, init):
        self.rows = copy.deepcopy(init["rows"])
        self.next_id = max([r["id"] for r in self.rows] or [0]) + 1

    def _match(self, r, col, op, val):
        a, b = r[col], val
        if op == "=":
            return a == b
        if op == "!=":
            return a != b
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b
        raise EnvError("bad op " + op)

    def call(self, name, args):
        if name == "table_select":
            cols = args.get("columns") or sorted(self.rows[0].keys())
            return [{c: r[c] for c in cols} for r in self.rows]
        if name == "table_filter":
            return [dict(r) for r in self.rows
                    if self._match(r, args["column"], args["op"], args["value"])]
        if name == "table_update":
            n = 0
            for r in self.rows:
                if self._match(r, args["where_column"], args["where_op"], args["where_value"]):
                    r[args["column"]] = args["value"]
                    n += 1
            return {"updated": n}
        if name == "table_insert":
            row = dict(args["row"])
            row["id"] = self.next_id
            self.next_id += 1
            self.rows.append(row)
            return {"id": row["id"]}
        if name == "table_delete":
            before = len(self.rows)
            self.rows = [r for r in self.rows
                         if not self._match(r, args["where_column"], args["where_op"], args["where_value"])]
            return {"deleted": before - len(self.rows)}
        if name == "table_aggregate":
            groups = {}
            for r in self.rows:
                g = r[args["group_by"]]
                groups.setdefault(g, []).append(r[args["column"]])
            out = {}
            for g, vals in groups.items():
                if args["op"] == "sum":
                    out[g] = sum(vals)
                elif args["op"] == "count":
                    out[g] = len(vals)
                elif args["op"] == "max":
                    out[g] = max(vals)
                elif args["op"] == "min":
                    out[g] = min(vals)
                else:
                    raise EnvError("bad aggregate op")
            return out
        raise EnvError("unknown tool " + name)

    def canonical(self):
        return sorted([dict(sorted(r.items())) for r in self.rows], key=lambda r: r["id"])

    def check(self, expected):
        return self.canonical() == sorted([dict(sorted(r.items())) for r in expected],
                                          key=lambda r: r["id"])


ENVS = {
    "calendar": CalendarEnv,
    "files": FilesEnv,
    "api": ApiEnv,
    "approval": ApprovalEnv,
    "tabular": TableEnv,
}


def make_env(env_name, init):
    return ENVS[env_name](init)
