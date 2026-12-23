"""Job 2 implementation (plain_code-style ranking).

Produces per-src scores via rank-normalized features, uniform per-dept weights,
and automatable fraction per pid.
"""
import json
import collections
import os
import re
import sys
sys.path.insert(0, '.')
from solution.common import Company, parse_name, extract_step_from_note

def _tier_from_runs(runs):
    for thr, t in [(62, 40), (175, 120), (457, 300), (1192, 800)]:
        if runs < thr:
            return t
    return 2000

def _wait_level(w):
    if w <= 0: return 0
    if w <= 1: return 1
    if w <= 4: return 2
    if w <= 12: return 3
    if w <= 30: return 4
    return 5

def build_job2(C, j1_meta, j3_recs, mp):
    """j1_meta: rows from build_job1 (with _pid,_a,_o,_ent,_rekey,_note).
    j3_recs: list of rec dicts with cid, mode, srcs.
    mp: truth map (optional)."""
    # Build info per src
    info = {}
    for r in j1_meta:
        if r.get('_note'):
            continue
        src = r['src']
        pid = r.get('_pid')
        ent = r.get('_ent')
        a = r.get('_a')
        o = r.get('_o')
        if not (pid and ent and a and o):
            continue
        L = C.by_step.get((ent, pid, a, o), [])
        info[src] = {
            'pid': pid, 'ent': ent, 'c': (a, o),
            'tags': r.get('tags', []),
            'L': L,
            'runs': sum(l['runs'] for l in L),
        }
    # Build note counts per (pid,a,o) from notes
    note_cnt = collections.defaultdict(lambda: [0, 0])
    for n in C.notes:
        if n.get('kind') not in ('complaint', 'checkin'):
            continue
        t = n['text'].lower()
        pid = None
        for nm, p in C.pname:
            if nm in t:
                pid = p
                break
        if pid is None:
            continue
        a, o = extract_step_from_note(n['text'])
        if not a or not o:
            continue
        # find cid matching (pid,a,o)
        cid = None
        for x in C.chk:
            pa, po = parse_name(x['name'])
            if pa == a and po == o and x['pid'] == pid:
                cid = mp['src'].get(x['src'])
                if cid is None:
                    continue
                break
        if cid is None:
            continue
        note_cnt[cid][0 if n['kind'] == 'complaint' else 1] += 1
    rows = []
    for src, x in info.items():
        L = x['L']
        runs = x['runs']
        r = max(1, runs)
        back_avg = sum(l['back'] for l in L) / r if r else 0.0
        am_avg = sum(l['amend'] for l in L) / r if r else 0.0
        wait_max = max([l['wait'] for l in L] or [0])
        comp = note_cnt.get(x.get('cid', ''), [0, 0])[0] if x.get('cid') else 0
        # we don't have cid per src here; compute comp/chk by src matching
        comp = 0
        chk = 0
        for n in C.notes:
            if n.get('kind') not in ('complaint', 'checkin'):
                continue
            if not any(r2['src'] == n['src'] for r2 in info.values()):
                pass
        # simpler: count notes whose src is in the set of srcs for this step
        srcs = set()
        # find srcs for this (pid,a,o)
        for r2 in info.values():
            if r2['pid'] == x['pid'] and r2['c'] == x['c']:
                srcs.add(r2['src'])
        for n in C.notes:
            if n.get('kind') in ('complaint', 'checkin') and n['src'] in srcs:
                if n['kind'] == 'complaint':
                    comp += 1
                else:
                    chk += 1
        vol = _tier_from_runs(runs)
        err = back_avg if r else 0.0
        rekey = 1.0 if 'rekey' in x['tags'] else 0.0
        nperf = len({l['perf'] for l in L if l.get('perf')})
        nent = max(1, len({l['entity'] for l in L}))
        var = min(1.0, nperf / nent) if nent else 0.0
        raw = [float(vol), err, float(comp), rekey, 0.0, float(wait_max), am_avg, float(chk)]
        rows.append((src, raw))
    # rank normalize each feature
    nfeat = 8
    col_vals = [sorted({float(r[1][k]) for r in rows}) for k in range(nfeat)]
    ranks = []
    for k in range(nfeat):
        vals = col_vals[k]
        pos = {v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)}
        ranks.append(pos)
    out = []
    for src, raw in rows:
        score = round(sum(ranks[k][raw[k]] for k in range(nfeat)) / nfeat, 5)
        out.append({'src': src, 'score': score})
    # automatable
    pid_auto = collections.defaultdict(lambda: [0, 0])
    for jr in j3_recs:
        md = mp['cid'].get(jr['cid']) if mp else None
        if not md or md.get('kind') != 'live':
            continue
        pid = md['pid']
        pid_auto[pid][0] += 1
        if jr['mode'] == 'automate':
            pid_auto[pid][1] += 1
    automatable = {p: round(v[1] / v[0], 4) for p, v in pid_auto.items() if v[0]}
    weights = {d['id']: [0.125] * nfeat for d in C.co['depts']}
    return out, {'weights': weights, 'automatable': automatable}
