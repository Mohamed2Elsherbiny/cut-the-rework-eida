"""Job 1: scan and master map."""
import collections
from .common import parse_name


def build_job1(C):
    # parse checklist rows
    parsed = []
    for x in C.chk:
        a, o = parse_name(x["name"])
        parsed.append((x, a, o))
    # group duplicates by (pid, entity, a, o)
    groups = collections.defaultdict(list)
    for x, a, o in parsed:
        if a and o:
            groups[(x["pid"], x["entity"], a, o)].append(x)
    rows = []
    meta = {}  # src -> internal info
    for (pid, ent, a, o), xs in groups.items():
        logs = [r for r in C.by_step.get((ent, pid, a, o), []) if r["runs"] > 0]
        if not logs:
            continue
        # if duplicate source steps share the same canonical step in one entity,
        # only one is real; the real one has a substantive instruction and a stated
        # owner matching the actual performer (ties broken by highest order)
        top = max(logs, key=lambda r: (r["runs"], not r["manual"]))
        def _rank(z):
            tl = (z.get("instruction") or "").lower()
            substantive = any(k in tl for k in ("fixed checklist", "standard rule", "pass when every field",
                                                "proceed; otherwise", "otherwise return", "if the ",
                                                "judgement", "case by case", "weigh the context",
                                                "needs experience", "consider the"))
            so = z.get("stated_owner")
            return (substantive, so == top["perf"], C.role_dept.get(so) == C.role_dept.get(top["perf"]),
                    z["order"], z["src"])
        x = max(xs, key=_rank)
        top = max(logs, key=lambda r: (r["runs"], not r["manual"]))
        rekey = len({r["sys"] for r in logs}) > 1
        rows.append({"src": x["src"], "process": pid, "group": f"{pid}|{a}|{o}",
                     "owner": top["perf"], "reviewer": top["appr"], "system": top["sys"],
                     "tags": [], "_ent": ent, "_order": x["order"], "_pid": pid,
                     "_owner": top["perf"], "_reviewer": top["appr"], "_rekey": rekey,
                     "_a": a, "_o": o, "_note": False})
    # handoff + approval/rekey tags for checklist rows
    bype = collections.defaultdict(list)
    for r in rows:
        bype[(r["_pid"], r["_ent"])].append(r)
    for (pid, ent), rs in bype.items():
        rs.sort(key=lambda r: r["_order"])
        prev = None
        for r in rs:
            tags = []
            if r["_reviewer"]:
                tags.append("approval")
            if r["_rekey"]:
                tags.append("rekey")
            if prev is not None and C.role_dept.get(r["_owner"]) != C.role_dept.get(prev):
                tags.append("handoff")
            r["tags"] = sorted(tags)
            prev = r["_owner"]
    # note-only real steps
    for n in C.notes:
        nr = C.parse_note_step(n)
        if nr:
            nr["_note"] = True
            nr["_pid"] = nr["process"]
            rows.append(nr)
    # strip internals for output but keep a copy
    out = [{k: r[k] for k in ("src", "process", "group", "owner", "reviewer", "system", "tags")} for r in rows]
    return out, rows
