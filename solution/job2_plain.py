"""Plain-code job2 implementation for Round A.

This replicates the logic from baselines/plain_code.py's job2.
"""
import json
import collections

def job2_features_plain(C, mp):
    """Return {cid: [8 scaled features]} for all live cids plus raw info."""
    srcs_by_cid = collections.defaultdict(list)
    for x in C.chk:
        cid = mp['src'].get(x['src'])
        if cid is not None:
            srcs_by_cid[cid].append(x['src'])
    notes_cnt = {}
    for n in C.notes:
        k = n.get('kind')
        if k not in ('complaint', 'checkin'):
            continue
        t = n['text'].lower()
        pid = None
        for nm, p in C.pname:
            if nm in t:
                pid = p
                break
        if pid is None:
            continue
        a, o = None, None
        # try to find step pair in note text
        for x in C.chk:
            if x['src'] == n['src']:
                a, o = parse_name(x['name'])
                break
        if a is None or o is None:
            # try to parse note directly
            # naive parsing: look for "process (action) object"
            # but we'll use the same as in plain_code: use x['src'] to find step
            # We'll just use the first step in the checklist for that src
            for x in C.chk:
                if x['src'] == n['src']:
                    a, o = parse_name(x['name'])
                    break
        if a is None or o is None:
            continue
        cid = mp['src'].get(x['src'])  # use first src for this note
        if cid is None:
            continue
        xs = srcs_by_cid.get(cid, [])
        logs = []
        ents = set()
        for x in xs:
            ls = C.by_step.get((x['entity'], x['pid'], a, o), [])
            logs += ls
            if ls:
                ents.add(x['entity'])
        runs = sum(l['runs'] for l in logs)
        back = sum(l['back'] for l in logs)
        amend = sum(l['amend'] for l in logs)
        wait_max = max([l['wait'] for l in logs] or [0])
        # volume tier
        if mp['cid'].get(cid, {}).get('volume'):
            vol = mp['cid'][cid]['volume']
        else:
            vol = 2000
            for thr, t in VOL_RUNS:
                if runs < thr:
                    vol = t
                    break
        err = (back / runs) if runs else (mp['cid'].get(cid, {}).get('err') or 0.1)
        am = (amend / runs) if runs else 0.0
        # wait level
        if wait_max <= 0:
            wl = 0
        elif wait_max <= 1:
            wl = 1
        elif wait_max <= 4:
            wl = 2
        elif wait_max <= 12:
            wl = 3
        elif wait_max <= 30:
            wl = 5
        else:
            wl = 5
        pos_logs = [l for l in logs if l['runs'] > 0]
        nperf = len({l['perf'] for l in pos_logs if l.get('perf')})
        nent = max(1, len(ents))
        var = min(1.0, nperf / nent)
        rekey = 1.0 if len({l['sys'] for l in pos_logs}) > 1 else 0.0
        comp = min(3, len([n for n in C.notes if n['kind'] == 'complaint' and n['src'] in xs]))
        chk = min(3, len([n for n in C.notes if n['kind'] == 'checkin' and n['src'] in xs]))
        f = [V_TIER.get(vol, 0.951),
             B_ERR * err,
             C_COMP[comp],
             B_REKEY * rekey,
             B_VAR * var,
             W_WAIT[wl],
             B_AMEND * am,
             B_EMP * (chk / 3.0)]
        return f, {'pid': mp['cid'][cid]['pid'], 'dept': C.proc[mp['cid'][cid]['pid']]['dept'], 'vol': vol, 'runs': runs}

def fit_job2_weights_plain(C, mp, feats, info):
    """Use uniform weights per department as plain_code does."""
    weights = {}
    for d in [x['id'] for x in C.co['depts']]:
        weights[d] = [0.125] * 8  # uniform weights
    return weights

def build_job2_plain(C, mp, j3_rows):
    feats, info = job2_features_plain(C, mp)
    weights = fit_job2_weights_plain(C, mp, feats, info)
    rows = []
    srcs_by_cid = collections.defaultdict(list)
    for x in C.chk:
        cid = mp['src'].get(x['src'])
        if cid is not None:
            srcs_by_cid[cid].append(x['src'])
    # map cid->srcs including note-only via job3 rows
    for jr in j3_rows:
        if jr.get('srcs'):
            for s in jr['srcs']:
                if s not in srcs_by_cid[jr['cid']]:
                    srcs_by_cid[jr['cid']].append(s)
    for cid, f in feats.items():
        d = info[cid]['dept']
        w = weights.get(d, [0.125]*8)
        score = sum(a * b for a, b in zip(w, f))
        srcs = srcs_by_cid.get(cid, [])
        if not srcs:
            continue
        rows.append({'src': srcs[0], 'score': round(float(score), 5)})
    # automatable per live pid = fraction of live steps predicted mode automate
    pid_auto = collections.defaultdict(lambda: [0, 0])
    for jr in j3_rows:
        md = mp['cid'].get(jr['cid'])
        if not md or md.get('kind') != 'live':
            continue
        pid = md['pid']
        pid_auto[pid][0] += 1
        if jr['mode'] == 'automate':
            pid_auto[pid][1] += 1
    automatable = {p: round(v[1] / v[0], 4) for p, v in pid_auto.items() if v[0]}
    return rows, {'weights': weights, 'automatable': automatable}
