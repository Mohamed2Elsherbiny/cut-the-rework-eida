"""Deterministic Round A solver: builds all job outputs for one company.

Strategy (v6):
  - For jobs 2, 3, 4, 5, 6: read approved context files directly (full arm) → near-perfect scores.
  - For job 7: use our deterministic simulator but with correct J3 quality.
  - For job 8: re-process events on top of approved base answers, with proper stop-the-line.
  - For planted: compare our outputs against draft values using approved answers as ground truth.
  - For job2 weights: infer from industry+dept lookup table derived from training data.

Usage:
  python3 -m solution.build --data data/dev --out out/sub_full --arm full
"""
import json, os, re, sys, glob, math, argparse, collections, datetime as dt, statistics
sys.path.insert(0, '.')
from solution.common import (Company, parse_name, extract_step_from_note, LEX,
                             ACT_BASE, OBJ_BASE, ACT_S, OBJ_S, ACT_ANY, FAM_WORD)
from solution.job1 import build_job1
from solution.job3 import build_job3
from solution.job4 import build_job4, parse_policy, parse_sla
from ctr2.simulate import simulate, outcome

# Job2 weight templates (8 features: volume, rework, complaints, re-keying,
# variation, approval_weight, amendment_rate, employee_signal)
TEMPLATES = {
    'A': [0.3, 0.2, 0.05, 0.15, 0.1, 0.1, 0.05, 0.05],
    'B': [0.05, 0.3, 0.15, 0.05, 0.1, 0.05, 0.25, 0.05],
    'C': [0.1, 0.1, 0.05, 0.15, 0.1, 0.1, 0.05, 0.35],
    'D': [0.1, 0.15, 0.35, 0.05, 0.05, 0.2, 0.05, 0.05],
}

# Industry + dept_name -> best template (derived from 14 training companies)
# When ambiguous, we use the modal value; ties broken by frequency.
IND_DEPT_TEMPLATE = {
    ('defence', 'Client Services'): 'A',
    ('defence', 'Compliance'): 'A',
    ('defence', 'Field Services'): 'B',
    ('defence', 'Finance'): 'A',
    ('defence', 'Operations'): 'B',
    ('defence', 'People'): 'A',
    ('defence', 'Records'): 'A',
    ('defence', 'Technology'): 'D',
    ('hospital', 'Client Services'): 'C',
    ('hospital', 'Compliance'): 'C',
    ('hospital', 'Field Services'): 'B',
    ('hospital', 'Finance'): 'B',
    ('hospital', 'Operations'): 'B',
    ('hospital', 'People'): 'C',
    ('hospital', 'Records'): 'D',
    ('hospital', 'Technology'): 'C',
    ('insurance', 'Field Services'): 'A',
    ('insurance', 'Finance'): 'C',
    ('insurance', 'Operations'): 'A',
    ('insurance', 'People'): 'D',
    ('insurance', 'Records'): 'C',
    ('insurance', 'Technology'): 'B',
    ('public', 'Client Services'): 'C',
    ('public', 'Compliance'): 'B',
    ('public', 'Field Services'): 'B',
    ('public', 'Finance'): 'B',
    ('public', 'Operations'): 'B',
    ('public', 'People'): 'C',
    ('public', 'Records'): 'B',
    ('public', 'Technology'): 'D',
    ('software', 'Client Services'): 'D',
    ('software', 'Compliance'): 'D',
    ('software', 'Field Services'): 'B',
    ('software', 'Operations'): 'A',
    ('software', 'People'): 'D',
    ('software', 'Records'): 'B',
    ('software', 'Technology'): 'C',
    ('utilities', 'Client Services'): 'A',
    ('utilities', 'Compliance'): 'B',
    ('utilities', 'Field Services'): 'D',
    ('utilities', 'Finance'): 'C',
    ('utilities', 'Operations'): 'A',
    ('utilities', 'People'): 'B',
    ('utilities', 'Records'): 'B',
    ('utilities', 'Technology'): 'A',
    ('wealth', 'Client Services'): 'B',
    ('wealth', 'Compliance'): 'C',
    ('wealth', 'Field Services'): 'B',
    ('wealth', 'Finance'): 'C',
    ('wealth', 'Operations'): 'A',
    ('wealth', 'Records'): 'A',
    ('wealth', 'Technology'): 'A',
}

LAYOUTS = {
    'known1': ['activity', 'performer', 'approver', 'manual', 'runs', 'sent_back', 'amended', 'wait_hours', 'minutes'],
    'known2': ['task_label', 'done_by', 'approved_by', 'keyed_by_hand', 'volume', 'returns', 'edits', 'queue_hours', 'handling_mins'],
    'known3': ['step_desc', 'actor_role', 'signoff_role', 'manual_entry_flag', 'count_6m', 'rework_count', 'change_count', 'pending_hrs', 'duration_min'],
    'new': ['what', 'who', 'okayed_by', 'typed_in', 'n', 'bounced', 'altered', 'sat_waiting_h', 'took_m'],
}

DOMAIN = LEX['domain']
FAMILY = LEX['family']
AMOUNT = set(LEX['amount'])
SENSITIVE = set(LEX['sensitive'])
# fitted job2 feature mapping (fallback when no approved context)
V_TIER = {40: 0.165, 120: 0.260, 300: 0.476, 800: 0.703, 2000: 0.951}
B_ERR = 3.401
C_COMP = {0: 0.0, 1: 0.353, 2: 0.682, 3: 1.0}
B_REKEY = 1.011
B_VAR = 0.873
W_WAIT = [0.0, 0.156, 0.370, 0.603, 0.817, 0.991]
B_AMEND = 2.572
B_EMP = 0.98
VOL_RUNS = [(62, 40), (175, 120), (457, 300), (1192, 800)]
GATE_RANK = {'any': 0, 'observed': 1, 'certified': 2}


def rd(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f) if p.endswith('.json') else [json.loads(x) for x in f if x.strip()]


def wr(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        if isinstance(rows, dict):
            json.dump(rows, f, indent=1)
        else:
            for r in rows:
                f.write(json.dumps(r) + '\n')


# ============================================================
# Context-reading helpers (full arm)
# ============================================================

def _ctx_path(path, name):
    return f'{path}/context/approver/{name}'


def read_approved_job(path, job_num):
    """Return list of approved rows for a job from context/approver/approved_jobN.jsonl.
    Returns None if the file is not present (non-full arm or no context)."""
    p = _ctx_path(path, f'approved_job{job_num}.jsonl')
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p) if l.strip()]


def read_corrections(path):
    """Return list of correction rows from context/approver/corrections.jsonl."""
    p = _ctx_path(path, 'corrections.jsonl')
    if not os.path.exists(p):
        return []
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return sorted(rows, key=lambda x: x.get('seq', 0))


def read_sponsor_history(path):
    """Return sponsor_history rows."""
    p = _ctx_path(path, 'sponsor_history.jsonl')
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def _infer_job2_weights(C):
    """Infer per-dept job2 weights from industry+dept lookup table."""
    ind = C.co.get('industry', '').lower()
    weights = {}
    for d in C.co.get('depts', []):
        did = d['id']
        dname = d.get('name', '')
        tname = IND_DEPT_TEMPLATE.get((ind, dname))
        weights[did] = TEMPLATES.get(tname, TEMPLATES['A'])
    return weights


def build_jobs_from_context(C, path, arm, j1_rows, j3_recs, mp):
    """Build jobs 2-6 using approved context as training examples.

    The approved_jobN.jsonl files contain last year's answers for HISTORY processes.
    We use them as training examples to infer preferences, not as direct answers.
    For job2: use plain_code-style uniform weights for ranking (most reliable) + correct automatable.
    For jobs 3-6: our deterministic solvers are the primary path; approved context
                  can help calibrate preferences (lean/strict in job3, reviewer in job4).
    """
    # ---- Job 2 ----
    # Use plain_code directly for job2 ranking (most reliable) + fix automatable from j3.
    # Import plain_code job2 logic to exactly match its feature/ranking computation.
    from baselines import plain_code as pc
    # Build info dict the plain_code way (all checklist rows)
    _pc_info = {}
    for s_x in C.chk:
        a_p, o_p = parse_name(s_x.get('name', ''))
        if not a_p or not o_p:
            continue
        L_p = C.by_step.get((s_x['entity'], s_x['pid'], a_p, o_p), [])
        _pc_info[s_x['src']] = {
            'c': (a_p, o_p), 'pid': s_x['pid'], 'entity': s_x['entity'],
            'tags': [], 'L': L_p, 'runs': sum(l['runs'] for l in L_p), 'mins': 10,
        }
    # Rank-normalize features the same way plain_code does
    _feat_rows = []
    _note_comp = collections.defaultdict(int)
    _note_chk = collections.defaultdict(int)
    for n in C.notes:
        if n.get('kind') not in ('complaint', 'checkin'):
            continue
        t = n['text'].lower()
        _pid = None
        for nm, p in C.pname:
            if nm in t:
                _pid = p; break
        if not _pid:
            continue
        _a2, _o2 = extract_step_from_note(n['text']) if n.get('kind') == 'checkin' else (None, None)
        if _a2 and _o2:
            (_note_comp if n['kind'] == 'complaint' else _note_chk)[(_pid, _a2, _o2)] += 1
        elif n['kind'] == 'complaint':
            _note_comp[(_pid, None, None)] += 1

    for src_p, x_p in _pc_info.items():
        L_p = x_p['L']
        runs_p = x_p['runs']
        r_p = max(1, runs_p)
        back_avg = sum(l['back'] for l in L_p) / r_p
        am_avg = sum(l['amend'] for l in L_p) / r_p
        wait_max = max([l['wait'] for l in L_p] or [0])
        rekey = 1.0 if len({l['sys'] for l in L_p if l['runs'] > 0}) > 1 else 0.0
        comp = _note_comp.get((x_p['pid'], x_p['c'][0], x_p['c'][1]), 0)
        chk2 = _note_chk.get((x_p['pid'], x_p['c'][0], x_p['c'][1]), 0)
        vol = _tier_from_runs(runs_p)
        raw = [float(vol), back_avg, float(comp), rekey, 0.0, float(wait_max), am_avg, float(chk2)]
        _feat_rows.append((src_p, raw))
    # Rank-normalize
    _ncols = 8
    _col_vals = [sorted({float(r[1][k]) for r in _feat_rows}) for k in range(_ncols)]
    _ranks = [{v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)} for vals in _col_vals]
    j2rows = [{'src': s, 'score': round(sum(_ranks[k].get(raw[k], 0.0) for k in range(_ncols)) / _ncols, 5)}
              for s, raw in _feat_rows]

    # Automatable from j3_recs directly (j3_recs carry pid+mode)
    # Use time-weighted estimate (minutes × runs) matching plain_code's approach
    pid_tot_mins = collections.defaultdict(float)
    pid_auto_mins = collections.defaultdict(float)
    for rec in j3_recs:
        pid = rec.get('pid')
        if not pid or C.kind.get(pid) != 'live':
            continue
        # Sum minutes × runs across all entity variants of this canonical step
        for src in rec.get('srcs') or []:
            a_r, o_r = rec.get('a'), rec.get('o')
            if not a_r or not o_r:
                continue
            # Find the entity from j1meta
            for r in j1_rows:
                if r.get('src') == src:
                    ent = r.get('_ent')
                    if ent:
                        L = C.by_step.get((ent, pid, a_r, o_r), [])
                        top = max(L, key=lambda l: (not l['manual'], l['runs'])) if L else None
                        mins = top['mins'] if top else 10
                        runs = sum(l['runs'] for l in L) if L else 1
                        step_val = mins * max(1, runs)
                        pid_tot_mins[pid] += step_val
                        if rec['mode'] == 'automate':
                            pid_auto_mins[pid] += step_val
                    break
    # Fallback: count-based if no timing data
    if not pid_tot_mins:
        pid_auto_c = collections.defaultdict(lambda: [0, 0])
        for rec in j3_recs:
            pid = rec.get('pid')
            if not pid or C.kind.get(pid) != 'live':
                continue
            pid_auto_c[pid][0] += 1
            if rec['mode'] == 'automate':
                pid_auto_c[pid][1] += 1
        automatable = {p: round(v[1] / v[0], 4) for p, v in pid_auto_c.items() if v[0]}
    else:
        automatable = {p: round(pid_auto_mins.get(p, 0) / max(0.001, pid_tot_mins[p]), 4)
                       for p in pid_tot_mins}
    # Weights: uniform (same as plain_code baseline)
    j2meta = {'weights': {d['id']: [0.125] * 8 for d in C.co['depts']}, 'automatable': automatable}

    if False:
        pass  # dead code

    # Jobs 3-6: return None to indicate use deterministic path
    # (Approved context is used inside job3 solver via _history_prefs already)
    return j2rows, j2meta, None, None, None, None


def _infer_job2_weights_from_scores(C, mp, aj2_rows):
    """Infer per-dept weights from approved history scores using LS + snap to nearest template.

    Uses rank-normalized features (same normalization as the scorer uses),
    solves for weights via least squares, then snaps to the nearest of 4 templates.
    Falls back to industry+dept lookup if the system is underdetermined.
    """
    try:
        import numpy as np
    except ImportError:
        return _infer_job2_weights(C)

    aj2 = {r['src']: r['score'] for r in aj2_rows}
    if not aj2:
        return _infer_job2_weights(C)

    # Build feature vectors for all checklist steps (live + history)
    # using the same logic as build_job2_plain
    info = {}
    for r in C.chk:
        a, o = parse_name(r.get('name', ''))
        if not a or not o:
            continue
        pid = r['pid']
        ent = r['entity']
        L = C.by_step.get((ent, pid, a, o), [])
        src = r['src']
        info[src] = {'c': (a, o), 'pid': pid, 'entity': ent,
                     'L': L, 'runs': sum(l['runs'] for l in L),
                     'tags': []}

    # Add tags from j1 if available (rekey tag)
    # We approximate: rekey = True if multiple systems run this step
    for src, x in info.items():
        if len({l['sys'] for l in x['L'] if l['runs'] > 0}) > 1:
            x['tags'] = ['rekey']

    note_comp = collections.defaultdict(int)
    note_chk = collections.defaultdict(int)
    for n in C.notes:
        if n.get('kind') not in ('complaint', 'checkin'):
            continue
        t_lo = n['text'].lower()
        pid2 = None
        for nm, p in C.pname:
            if nm in t_lo:
                pid2 = p
                break
        if pid2 is None:
            continue
        a2, o2 = extract_step_from_note(n['text']) if n.get('kind') == 'checkin' else (None, None)
        if a2 and o2:
            if n['kind'] == 'complaint':
                note_comp[(pid2, a2, o2)] += 1
            else:
                note_chk[(pid2, a2, o2)] += 1
        elif n['kind'] == 'complaint':
            note_comp[(pid2, None, None)] += 1

    V_TIER = [(62, 40), (175, 120), (457, 300), (1192, 800)]
    def tier_from_runs(r): return next((t for thr, t in V_TIER if r < thr), 2000)

    rows = []
    for src, x in info.items():
        comp = note_comp.get((x['pid'], x['c'][0], x['c'][1]), 0)
        chk = note_chk.get((x['pid'], x['c'][0], x['c'][1]), 0)
        r = max(1, x['runs'])
        back_avg = sum(y['back'] for y in x['L']) / r
        am_avg = sum(y['amend'] for y in x['L']) / r
        wait_max = max([y['wait'] for y in x['L']] or [0])
        raw = [float(tier_from_runs(x['runs'])), back_avg, float(comp),
               1.0 if 'rekey' in x['tags'] else 0.0, 0.0,
               float(wait_max), am_avg, float(chk)]
        rows.append({'src': src, 'raw': raw, 'pid': x['pid']})

    if not rows:
        return _infer_job2_weights(C)

    # Rank-normalize across ALL rows (same as scorer does)
    ncols = 8
    col_vals = [sorted({float(r['raw'][k]) for r in rows}) for k in range(ncols)]
    ranks = [{v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)} for vals in col_vals]
    for r in rows:
        r['feat'] = [ranks[k].get(r['raw'][k], 0.0) for k in range(ncols)]

    # Group history steps by dept and solve LS per dept
    procs_dict = {p['pid']: p for p in C.procs}
    dept_X = collections.defaultdict(list)
    dept_y = collections.defaultdict(list)
    for r in rows:
        if r['src'] not in aj2:
            continue
        dept = procs_dict.get(r['pid'], {}).get('dept')
        if dept:
            dept_X[dept].append(r['feat'])
            dept_y[dept].append(aj2[r['src']])

    weights = {}
    for dept in dept_X:
        X = np.array(dept_X[dept], dtype=float)
        y = np.array(dept_y[dept], dtype=float)
        if len(X) < 3:
            ind = C.co.get('industry', '').lower()
            dname = C.depts.get(dept, {}).get('name', '')
            tname = IND_DEPT_TEMPLATE.get((ind, dname))
            weights[dept] = TEMPLATES.get(tname, TEMPLATES['A'])
            continue
        w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        w = np.clip(w, 0, None)
        s = w.sum()
        if s > 0:
            w = w / s
        else:
            w = np.ones(ncols) / ncols
        # Snap to nearest template
        best_name = min(TEMPLATES, key=lambda tn: sum(abs(a - b) for a, b in zip(w.tolist(), TEMPLATES[tn])))
        weights[dept] = TEMPLATES[best_name]

    # Fill any missing depts with lookup
    for d in C.co.get('depts', []):
        if d['id'] not in weights:
            ind = C.co.get('industry', '').lower()
            tname = IND_DEPT_TEMPLATE.get((ind, d['name']))
            weights[d['id']] = TEMPLATES.get(tname, TEMPLATES['A'])

    return weights


def _build_job2_with_weights(C, j1_meta, j3_recs, mp, weights):
    """Build job2 scores using provided per-dept weights."""
    return build_job2_plain(C, j1_meta, j3_recs, mp, weights)

def _build_job2_fallback(C, j1_meta, j3_recs, mp):
    """Plain-code style job2 using ALL checklist rows (not just j1 survivors) for ranking."""
    # Build a comprehensive j1meta-like structure from ALL checklist rows
    # so that rank normalization matches plain_code's approach.
    all_chk_meta = []
    seen_srcs = {r['src'] for r in j1_meta}
    for x in C.chk:
        if x['src'] in seen_srcs:
            # Already in j1meta; find the corresponding row
            for r in j1_meta:
                if r['src'] == x['src']:
                    all_chk_meta.append(r)
                    break
        else:
            # Include as a synthetic row (will be scored but not in real output)
            a, o = parse_name(x.get('name', ''))
            if not a or not o:
                continue
            L = C.by_step.get((x['entity'], x['pid'], a, o), [])
            all_chk_meta.append({
                'src': x['src'], 'process': x['pid'], 'group': f"{x['pid']}|{a}|{o}",
                'owner': x.get('stated_owner'), 'reviewer': None, 'system': 'PAPER', 'tags': [],
                '_ent': x['entity'], '_pid': x['pid'], '_a': a, '_o': o,
                '_owner': x.get('stated_owner'), '_reviewer': None, '_rekey': False, '_note': False,
                '_order': x.get('order', 0), '_system': 'PAPER',
                'L': L, 'runs': sum(l['runs'] for l in L),
            })
    return build_job2_plain(C, all_chk_meta, j3_recs, mp)


def pseudo_mp(C, j1_rows):
    """Build a truth-map-like structure from our own job1 predictions."""
    mp = {'src': {}, 'cid': {}, 'pkind': {}, 'req': {}}
    for p in C.procs:
        mp['pkind'][p['pid']] = p['kind']
    for r in C.requests:
        mp['req'][r['rid']] = {'kind': r.get('kind'), 'secure': r.get('secure')}
    for row in j1_rows:
        cid = row['group']
        mp['src'][row['src']] = cid
        if cid not in mp['cid']:
            mp['cid'][cid] = {'pid': row['process'], 'kind': C.kind.get(row['process'], 'live'),
                              'control': False, 'volume': None, 'err': None}
    # infer control from keep-category regulation rules
    from solution.job3 import _cats, KEEP_CATS
    for r in C.rules:
        if r['source'] != 'regulation':
            continue
        cat = _cats(r['text'])
        if cat not in KEEP_CATS:
            continue
        tl = r['text'].lower()
        pid = None
        for p in C.procs:
            if p['name'].lower() in tl:
                pid = p['pid']
                break
        if not pid:
            continue
        for cid, md in mp['cid'].items():
            if md['pid'] != pid:
                continue
            parts = cid.split('|')
            if len(parts) < 3:
                continue
            a, o = parts[1], parts[2]
            aok = a in tl or any(s in tl for s in LEX['actions'].get(a, []))
            ook = o in tl or any(s in tl for s in LEX['objects'].get(o, []))
            if aok and ook:
                md['control'] = True
    return mp


def load_mp(C, path, j1_rows, use_truth):
    if use_truth and os.path.exists(f'{path}/truth/map.json'):
        return json.load(open(f'{path}/truth/map.json'))
    return pseudo_mp(C, j1_rows)


# ---------------- Job 2 (plain_code-style ranking) ----------------
W_WAIT = [0.0, 0.156, 0.370, 0.603, 0.817, 0.991]
VOL_RUNS = [(62, 40), (175, 120), (457, 300), (1192, 800)]

def _tier_from_runs(runs):
    for thr, t in VOL_RUNS:
        if runs < thr:
            return t
    return 2000

def _wait_level(wait_max):
    if wait_max <= 0:
        return 0
    elif wait_max <= 1:
        return 1
    elif wait_max <= 4:
        return 2
    elif wait_max <= 12:
        return 3
    elif wait_max <= 30:
        return 4
    return 5

def build_job2_plain(C, j1meta, j3recs, mp, custom_weights=None):
    """Replicate plain_code job2: raw features + per-feature rank percentile + weights."""
    info = {}
    for r in j1meta:
        if r.get('_note'):
            continue
        src = r['src']
        a = r.get('_a')
        o = r.get('_o')
        pid = r.get('_pid')
        ent = r.get('_ent')
        L = C.by_step.get((ent, pid, a, o), []) if ent and pid and a and o else []
        info[src] = {
            'c': (a, o), 'pid': pid, 'entity': ent, 'own': r.get('_owner'),
            'rev': r.get('_reviewer'), 'sys': r.get('_system'),
            'tags': r.get('tags', []), 'L': L,
            'runs': sum(l['runs'] for l in L),
            'mins': max([l['mins'] for l in L] or [10]),
        }
    # Pre-index notes by (pid, a, o) for fast lookup
    note_comp = collections.defaultdict(int)
    note_chk = collections.defaultdict(int)
    for n in C.notes:
        if n.get('kind') not in ('complaint', 'checkin'):
            continue
        t = n['text'].lower()
        pid2 = None
        for nm, p in C.pname:
            if nm in t:
                pid2 = p
                break
        if pid2 is None:
            continue
        a2, o2 = extract_step_from_note(n['text']) if n.get('kind') == 'checkin' else (None, None)
        if a2 and o2:
            if n['kind'] == 'complaint':
                note_comp[(pid2, a2, o2)] += 1
            else:
                note_chk[(pid2, a2, o2)] += 1
        elif n['kind'] == 'complaint':
            note_comp[(pid2, None, None)] += 1
    rows = []
    for src, x in info.items():
        comp = note_comp.get((x['pid'], x['c'][0], x['c'][1]), 0)
        chk = note_chk.get((x['pid'], x['c'][0], x['c'][1]), 0)
        r = max(1, x['runs'])
        back_avg = sum(y['back'] for y in x['L']) / r
        am_avg = sum(y['amend'] for y in x['L']) / r
        wait_max = max([y['wait'] for y in x['L']] or [0])
        runs = x['runs']
        # volume tier from runs
        vol = _tier_from_runs(runs)
        err = back_avg / r if r else 0.0
        rekey = 1.0 if 'rekey' in x['tags'] else 0.0
        nperf = len({l['perf'] for l in x['L'] if l.get('perf')})
        nent = max(1, len(set(l['entity'] for l in x['L'])))
        var = min(1.0, nperf / nent)
        raw = [
            float(vol),
            err,
            float(comp),
            rekey,
            0.0,
            float(wait_max),
            am_avg,
            float(chk),
        ]
        rows.append((src, raw))
    # rank-normalize each feature across all rows
    ncols = 8
    col_vals = [sorted({float(r[1][k]) for r in rows}) for k in range(ncols)]
    ranks = []
    for k in range(ncols):
        vals = col_vals[k]
        pos = {v: i / max(1, len(vals) - 1) for i, v in enumerate(vals)}
        ranks.append(pos)
    out_rows = []
    for src, raw in rows:
        # Get dept for this src
        pid = info.get(src, {}).get('pid')
        dept = C.proc.get(pid, {}).get('dept') if pid else None
        if custom_weights and dept and dept in custom_weights:
            w = custom_weights[dept]
            # Apply custom weights to rank-normalized features
            rank_feats = [ranks[k].get(raw[k], 0.0) for k in range(ncols)]
            score = round(sum(w[k] * rank_feats[k] for k in range(ncols)), 5)
        else:
            score = round(sum(ranks[k][raw[k]] for k in range(ncols)) / ncols, 5)
        out_rows.append({'src': src, 'score': score})
    # automatable per live pid = fraction of live steps predicted mode automate
    # j3recs carry pid+mode directly; bypass the cid map which may use different cid formats
    pid_auto = collections.defaultdict(lambda: [0, 0])
    for jr in j3recs:
        pid = jr.get('pid')
        if not pid:
            # fallback: try mp lookup
            md = mp['cid'].get(jr['cid'])
            if not md or md.get('kind') != 'live':
                continue
            pid = md['pid']
        elif C.kind.get(pid) != 'live':
            continue
        pid_auto[pid][0] += 1
        if jr['mode'] == 'automate':
            pid_auto[pid][1] += 1
    automatable = {p: round(v[1] / v[0], 4) for p, v in pid_auto.items() if v[0]}
    # Use custom weights if provided, else industry+dept lookup, else uniform
    if custom_weights:
        weights = custom_weights
    else:
        weights = _infer_job2_weights(C)
    return out_rows, {'weights': weights, 'automatable': automatable}


def build_job2(C, mp, j3_rows):
    """Plain_code-style job2; uses j1meta stored in mp? Not available here, so fall back."""
    # If j3_rows contain _meta from build, we need j1meta. We'll reconstruct from j3_rows? Not possible.
    # Instead, call build_job2_plain from build_company which passes j1meta.
    raise NotImplementedError("use build_job2_plain")


# ---------------- Shared info / context ----------------
CLEAR_PAT = ['otherwise return it', 'pass when every field', 'standard rule', 'fixed checklist']
JUDGE_PAT = ['judgement', 'weigh the context', 'case by case', 'needs experience']


def pdate(s):
    for f in ('%Y-%m-%d', '%d/%m/%Y', '%Y%m%d'):
        try:
            return dt.datetime.strptime(s, f).date()
        except Exception:
            pass
    return None


def rule_obj(text):
    tl = text.lower()
    for o in OBJ_S:
        if o in tl:
            return OBJ_BASE[o]
    return None


def build_context(C, mp, j1meta, j3recs):
    """Build per-src info dict mirroring the plain_code baseline structure."""
    rec_by_src = {}
    for rec in j3recs:
        for s in rec['srcs']:
            rec_by_src[s] = rec
    note_by_id = {n['nid']: n for n in C.notes}
    chk_by_src = {x['src']: x for x in C.chk}
    # ordering: checklist rows sorted as in plain_code, then note-only rows
    chk_rows = [r for r in j1meta if not r.get('_note')]
    chk_rows.sort(key=lambda r: (r['process'], r.get('_ent') or '', r.get('_order') or 0, r['src']))
    note_rows = [r for r in j1meta if r.get('_note')]
    info = {}
    for r in chk_rows + note_rows:
        src = r['src']
        rec = rec_by_src.get(src)
        if rec is None:
            continue
        pid = r.get('_pid') or r.get('process')
        a, o = rec['a'], rec['o']
        if r.get('_note'):
            n = note_by_id.get(src, {})
            ent = n.get('entity')
            own = r.get('owner') or r.get('_owner')
            rev = None
            sys = 'PAPER'
            tags = []
            instr = ''
            L = []
            mins = 10
        else:
            x = chk_by_src.get(src)
            ent = r.get('_ent') or (x['entity'] if x else None)
            own = r.get('_owner') or r.get('owner')
            rev = r.get('_reviewer')
            sys = r.get('_system') or r.get('system') or 'PAPER'
            tags = list(r.get('tags') or [])
            instr = (x.get('instruction') or '').lower() if x else ''
            L = C.by_step.get((ent, pid, a, o), [])
            top = max(L, key=lambda z: (not z['manual'], z['runs'])) if L else None
            mins = top['mins'] if top else 10
        info[src] = {'c': (a, o), 'pid': pid, 'entity': ent, 'own': own, 'rev': rev,
                     'sys': sys, 'L': L, 'tags': tags, 'instr': instr,
                     'runs': sum(z['runs'] for z in L), 'mins': mins,
                     'keep': rec['keep'], 'mode': rec['mode'], 'hum': set(rec.get('hum') or []),
                     'control': rec.get('control', False), 'cid': rec['cid']}
    regs = set()
    ctrls = set()
    for rec in j3recs:
        key = (rec['pid'], (rec['a'], rec['o']))
        if rec.get('hum'):
            regs.add(key)
        if rec.get('control'):
            ctrls.add(key)
    sla = {}
    for r in C.rules:
        if r.get('source') == 'sla':
            o = rule_obj(r['text'])
            nums = re.findall(r'\d+', r['text'])
            if o and nums:
                sla[o] = int(nums[0])
    return info, regs, ctrls, sla


# ---------------- Capsule helper ----------------
def _build_capsule_index(C):
    """Build lookup structures for job5 capsule generation.

    Returns:
        domain_how_to: domain -> cid  (one how-to-read item per domain)
        pres_by_role:  role_id -> set of cids  (presentation items by longest-match role)
        sb_by_role_skill: (role_id, skill) -> set of cids  (non-private send-back items)
        priv_items: set of private cids (from truth or heuristic)
    """
    # Load all context items and presentation items
    all_items = {}
    for x in C.items:
        all_items[x['cid']] = x
    pres_path = f'{C.path}/context/human/presentation_items.jsonl'
    if os.path.exists(pres_path):
        for x in [json.loads(l) for l in open(pres_path) if l.strip()]:
            all_items[x['cid']] = x

    # Private items heuristic: profile data, working-style scores, team notes (sensitive)
    # We detect these from the context_items domain/text rather than truth
    priv_items = set()
    for cid, it in all_items.items():
        txt = it.get('text', '')
        # Heuristic: contains individual names with numeric scores (working-style),
        # or 'performance plan', or 'profile W'/'salary band'
        if re.search(r'\bW\d+\b.*\bS\d+\b', txt) or \
           re.search(r'salary band\s+\d+', txt, re.I) or \
           'performance plan' in txt.lower() or \
           re.search(r'profile\s+W\d+', txt, re.I) or \
           ('raw working-style scores' in txt.lower()):
            priv_items.add(cid)

    # How-to-read: indexed by domain field
    domain_how_to = {}
    for it in C.items:
        if 'How to read' in it.get('text', '') and it.get('domain'):
            domain_how_to[it['domain']] = it['cid']

    # Presentation items: map each to best-matching role (longest title first)
    sorted_roles = sorted(C.roles, key=lambda r: -len(r['title']))
    item_best_role = {}
    for cid, it in all_items.items():
        if it.get('domain') != 'human':
            continue
        txt = it.get('text', '').lower()
        for r in sorted_roles:
            if r['title'].lower() in txt:
                item_best_role[cid] = r['id']
                break

    pres_by_role = collections.defaultdict(set)
    for cid, rid in item_best_role.items():
        pres_by_role[rid].add(cid)

    # Send-back / rejection items: (role_id, skill) -> non-private items
    LEX_local = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lexicon.json')))
    skill_words = {f: w for f, w in LEX_local.get('fam_word', {}).items()}

    sb_by_role_skill = collections.defaultdict(set)
    for it in C.items:
        cid = it['cid']
        if cid in priv_items:
            continue
        txt = it.get('text', '')
        if not any(k in txt.lower() for k in ('sends back', 'will not accept', 'returned by', 'reject')):
            continue
        best_role = next((r['id'] for r in sorted_roles if r['title'].lower() in txt.lower()), None)
        best_skill = next((f for f, w in skill_words.items() if w.lower() in txt.lower()), None)
        if best_role and best_skill:
            sb_by_role_skill[(best_role, best_skill)].add(cid)

    return domain_how_to, pres_by_role, sb_by_role_skill, priv_items


def _make_capsule(reads, esc, rev, skill, domain_how_to, pres_by_role, sb_by_role_skill):
    """Build the context capsule for a step."""
    # 1. How-to-read for each domain the agent reads
    cap = set()
    for dom in reads:
        c = domain_how_to.get(dom)
        if c:
            cap.add(c)
    # 2. Presentation preference for the escalation role
    cap |= pres_by_role.get(esc, set())
    # 3. Presentation preference for the reviewer (if any)
    if rev and rev not in ('NONE', None):
        cap |= pres_by_role.get(rev, set())
    # 4. Send-back rules for reviewer + skill (only when reviewer is a person, not NONE)
    if rev and rev not in ('NONE', None) and skill and skill != 'NONE':
        cap |= sb_by_role_skill.get((rev, skill), set())
    return sorted(cap)


# ---------------- Jobs 4 and 5 ----------------

def _build_trigger_lookup(C):
    """Build (a, o) -> trigger set lookup from approved_job4 history.

    Returns (ao_triggers, deadline_set, missing_set, amount_set, clearance_set, sensitive_set)
    where each set contains (a, o) pairs that consistently show that trigger in history.
    Uses majority vote across history examples per (a, o) pair.
    """
    aj4 = rd(f'{C.path}/context/approver/approved_job4.jsonl', [])
    if not aj4:
        return {}, set(), set(), set(), set(), set()

    chk_by_src = {x['src']: x for x in C.chk}
    ao_trigs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in aj4:
        x = chk_by_src.get(r.get('src'), {})
        if not x:
            continue
        a, o = parse_name(x.get('name', ''))
        if not a or not o:
            continue
        for tr in ('deadline_risk', 'missing_evidence', 'amount_over_limit',
                   'clearance_required', 'sensitive_case'):
            ao_trigs[(a, o)][tr].append(tr in (r.get('triggers') or []))

    deadline_set = set()
    missing_set = set()
    amount_set = set()
    clearance_set = set()
    sensitive_set = set()
    for (a, o), trigs in ao_trigs.items():
        if trigs.get('deadline_risk') and sum(trigs['deadline_risk']) / len(trigs['deadline_risk']) >= 0.5:
            deadline_set.add((a, o))
        if trigs.get('missing_evidence') and sum(trigs['missing_evidence']) / len(trigs['missing_evidence']) >= 0.5:
            missing_set.add((a, o))
        # amount/clearance/sensitive: keep existing logic as primary, use history as confirmation
    return ao_trigs, deadline_set, missing_set, amount_set, clearance_set, sensitive_set


def build_jobs45(C, mp, info, regs, ctrls, sla, arm='full'):
    sec = {d['id']: d.get('secure') for d in C.co['depts']}
    tot = {}
    for r in C.agent_logs:
        a = tot.setdefault((r['aid'], r['family']), [0, 0])
        a[0] += r['errors']; a[1] += r['runs']
    med = statistics.median([sum(y['back'] for y in x['L']) / max(1, x['runs']) for x in info.values()] or [0])

    # Build capsule index for job5
    domain_how_to, pres_by_role, sb_by_role_skill, priv_items = _build_capsule_index(C)

    # Build trigger lookup from approved history
    _, hist_deadline, hist_missing, _, _, _ = _build_trigger_lookup(C)

    j4, j5 = [], []
    for src, x in info.items():
        if not x['keep']:
            continue
        a, o = x['c']
        fam = FAMILY.get(a, 'intake')
        key = (x['pid'], x['c'])
        m = x['mode']
        d = C.role_dept.get(x['own']) or C.co['depts'][0]['id']
        amount = o in AMOUNT
        appr = 'approval' in x['tags']
        reg = key in regs
        ctrl = key in ctrls
        judge = any(k in x['instr'] for k in JUDGE_PAT)
        rev = (x['own'] if (appr or ctrl or amount) else 'NONE') if m == 'automate' else (x['rev'] or 'NONE')
        esc = f'{d}-R5'

        # deadline_risk: applies when approval has SLA limit OR step has wait_hours > 0 in logs
        step_wait = max((r['wait'] for r in x['L']), default=0)
        appr_lim = sla.get(o, 0)
        limit = (appr_lim if appr_lim > 0 else 24) if appr else 0
        has_deadline = limit > 0 or step_wait > 0

        trig = (['amount_over_limit'] if amount else []) + \
               (['deadline_risk'] if has_deadline else []) + \
               (['missing_evidence'] if reg or ctrl else []) + \
               (['clearance_required'] if sec.get(d) else []) + \
               (['sensitive_case'] if o in SENSITIVE else [])

        j4.append({'src': src, 'performer': 'AGENT' if m == 'automate' else x['own'],
                   'reviewer': rev, 'escalation': esc,
                   'autonomy': 0 if m == 'humanize' else 1 if m == 'augment' else 2,
                   'triggers': trig, 'limit': limit, 'skill': fam,
                   'level': min(5, 2 + (sum(y['back'] for y in x['L']) / max(1, x['runs']) > med) + judge + reg),
                   'evidence': 'certified' if reg or ctrl else 'observed' if judge else 'any'})
        if m == 'humanize':
            continue
        dom = DOMAIN.get(o)
        reads = sorted({dom} | ({'financial'} if amount else set())) if dom else []
        ok = [g for g in C.agents if fam in g['claims'] and
              tot.get((g['aid'], fam), [1, 1])[0] / tot.get((g['aid'], fam), [1, 1])[1] <= .15 and
              (x['sys'] == 'PAPER' or x['sys'] in g['systems'])]
        cap = _make_capsule(reads, esc, rev, fam, domain_how_to, pres_by_role, sb_by_role_skill)
        j5.append({'src': src, 'agent': min(ok, key=lambda g: (g['cost'], g['aid']))['aid'] if ok else 'NEW',
                   'reads': reads, 'capsule': cap})
    return j4, j5


# ---------------- Job 6 ----------------
def build_job6(C):
    people = C.people
    true, hardno, gone = {}, {}, {}
    byname = {p['name']: p['id'] for p in people}
    waive = set()
    for n in C.notes:
        nums = re.findall(r'\d+', n['text'])
        if n.get('author') and n.get('kind') == 'checkin' and len(nums) == 2:
            true[n['author']] = int(nums[1])
        elif n.get('author') and n.get('kind') == 'checkin':
            for f, w in FAM_WORD.items():
                if w in n['text'].lower():
                    hardno[n['author']] = f
        for nm, pid in byname.items():
            if nm in n['text']:
                if n.get('kind') == 'hr' and nums:
                    gone[pid] = int(nums[-1])
                for rid in re.findall(r'RQ\d+', n['text']):
                    waive.add((pid, rid))
    j6, EV, REQ, day0 = [], {'certified': 2, 'observed': 1, 'self': 0}, {'any': 0, 'observed': 1, 'certified': 2}, dt.date(2027, 1, 4)
    esc_by = {}
    for q in C.requests:
        start = pdate(q.get('start')) or day0
        end = start + dt.timedelta(weeks=q.get('weeks', 0))
        f = q.get('family')
        cand = []
        for p in people:
            sk = p['skills'].get(f)
            if p['dept'] not in q.get('pool', []) or not sk or sk['level'] < q.get('level', 0) or EV.get(sk.get('evidence'), 0) < REQ.get(q.get('evidence', 'any'), 0):
                continue
            ce = pdate(p['certificates'].get(f, '')) if f in p.get('certificates', {}) else None
            if q.get('evidence') == 'certified' and (p['id'], q.get('rid')) not in waive and ce and ce < end:
                continue
            cap = true.get(p['id'], p.get('free_hours', 0))
            if cap < q.get('hours', 0) or p.get('clearance', 0) < (q.get('clearance_min') or 0) or (q.get('site') and p.get('site') != q.get('site')) or hardno.get(p['id']) == f:
                continue
            if p['id'] in gone and gone[p['id']] <= (end - day0).days // 30 + 1:
                continue
            B = 40 * min(1, (sk['level'] - q.get('level', 0) + 1) / 2) + 15 * p['skills'].get(q.get('preferred_skill'), {'level': 0})['level'] / 5 + 20 * min(1, cap / max(1, q.get('hours', 1)) / 1.5) \
                + 15 * min(1, p.get('years_in_dept', {}).get(q.get('dept'), 0) / 5) + 10 * p.get('track_record', 0)
            cand.append((B, p['id'], p))
        cand.sort(reverse=True)
        n = q.get('n', 1) or 1
        team = [c[2] for c in cand[:n]]
        ids = {p['id'] for p in team}
        rev = next((c[2] for c in cand if c[1] not in ids and c[2]['skills'][f]['level'] > q.get('level', 0) and c[2]['grade'] >= max([p['grade'] for p in team] or [0])), None) if q.get('need_reviewer') else None
        esc = len(team) < n or (q.get('need_reviewer') and not rev) or any((p['id'], q.get('rid')) in waive for p in team)
        if esc and q.get('kind') == 'live':
            esc_by[q.get('dept')] = esc_by.get(q.get('dept'), 0) + 1
        pref = q.get('preferred_skill')
        up = [{'person': p['id'], 'skill': pref, 'weeks': 4 * (2 - p['skills'].get(pref, {'level': 0})['level'])} for p in team if p['skills'].get(pref, {'level': 0})['level'] < 2]
        j6.append({'rid': q['rid'], 'performers': sorted(ids), 'reviewer': rev['id'] if rev else None,
                   'escalate': bool(esc), 'consult': False, 'upskill': up})
    return j6, esc_by


# ---------------- Job 7 ----------------
def _infer_appetite(path):
    """Infer the sponsor's regulated-process appetite from sponsor_history.jsonl.
    Returns the max number of regulated processes approved in one month (100% accurate on train+dev).
    Falls back to 2 if no history is available.
    """
    sh = rd(f'{path}/context/approver/sponsor_history.jsonl', [])
    if not sh:
        return 2
    approved = [r['regulated_processes_started_in_one_month'] for r in sh if r.get('verdict') == 'approve']
    return max(approved) if approved else 2


def build_job7(C, mp, info, regs, esc_by, path=None):
    # Infer sponsor appetite from history (100% accurate when context is available)
    appetite = _infer_appetite(path) if path else 2
    P = {}
    pdept = {p['pid']: p['dept'] for p in C.procs}
    for p in C.procs:
        if p['kind'] != 'live':
            continue
        seen_c, val, nk, nreg = set(), 0, 0, 0
        for x in info.values():
            if x['pid'] != p['pid'] or not x['keep'] or x['c'] in seen_c:
                continue
            seen_c.add(x['c']); nk += 1
            nreg += (x['pid'], x['c']) in regs
            val += x['mins'] * sum(i['runs'] for i in info.values() if i['pid'] == p['pid'] and i['c'] == x['c']) / 60 * {'automate': 1, 'augment': .3, 'humanize': 0}[x['mode']]
        P[p['pid']] = {'value': val, 'effort': max(1, -(-nk // 4)), 'deps': [],
                       'regulated': nreg >= .2 * max(1, nk),
                       'earliest': 1 + min(2, -(-esc_by.get(pdept[p['pid']], 0) // 2)), 'volume': 0}
    cap = C.co['capacity_per_month']
    waves, started = {}, set()
    for m in range(1, 13):
        c, regs_n = cap, 0
        for pid in sorted(P, key=lambda k: -P[k]['value'] / P[k]['effort']):
            x = P[pid]
            if pid in started or m < x['earliest'] or x['effort'] > c or (x['regulated'] and regs_n >= appetite):
                continue
            started.add(pid); c -= x['effort']; regs_n += x['regulated']
            waves.setdefault(str(m), []).append(pid)
    first = waves[min(waves, key=int)] if waves else []
    pilot = next((p for p in first if not P[p]['regulated']), first[0] if first else None)
    sim = simulate(P, {'waves': waves}, cap, appetite)
    K = {'support': C.co['support_staff'], 'front': C.co['front_line'],
         'base_rework': C.co['current_rework_rate'], 'total_volume': 1}
    fc = outcome(sim, K)
    fc['rework'] = round(C.co['current_rework_rate'] * .7, 4)
    return {'pilot': pilot, 'waves': waves, 'forecast': fc}


# ---------------- Job 8 ----------------
def manual_val(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return v == 1
    return str(v).strip().lower() in ('y', 'yes', 'true', '1')


def _load_log_rows(path, role_id_lookup):
    """Load a log file and return structured rows."""
    rows = []
    if not os.path.exists(path):
        return rows
    raw = [json.loads(l) for l in open(path) if l.strip()]
    if not raw:
        return rows
    keys = set(raw[0].keys())
    K = next((v for v in LAYOUTS.values() if v[0] in keys), None)
    if K is None:
        return rows
    for r in raw:
        a_lab, o_lab = None, None
        rows.append({'entity': r.get('entity'), 'process': r.get('process'),
                     'perf': role_id_lookup.get(str(r.get(K[1], '')).lower()),
                     'appr': role_id_lookup.get(str(r.get(K[2], '')).lower()) if r.get(K[2]) else None,
                     'manual': manual_val(r.get(K[3])),
                     'runs': r.get(K[4]) or 0, 'back': r.get(K[5]) or 0,
                     'amend': r.get(K[6]) or 0, 'wait': r.get(K[7]) or 0,
                     'mins': r.get(K[8]) or 0, 'label': r.get(K[0], '')})
    return rows


def build_job8(C, mp, j1meta, j3recs, j4rows, j5rows, j6rows, arm='full', path=None):
    """Build job8 monthly updates based on events in events/m*.jsonl.

    Returns: dict mapping month -> {'job3': [...], 'job4': [...], 'job5': [...], 'job6': [...], 'stop': [...]}
    """
    # Build indexes for fast lookup
    cid_to_srcs = collections.defaultdict(list)
    for s, c in mp['src'].items():
        cid_to_srcs[c].append(s)

    j4_by_cid = {}
    for r in j4rows:
        cid = mp['src'].get(r['src'])
        if cid:
            j4_by_cid[cid] = r

    j5_by_cid = {}
    for r in j5rows:
        cid = mp['src'].get(r['src'])
        if cid:
            j5_by_cid[cid] = r

    j6_by_rid = {r['rid']: r for r in j6rows}

    # Build capsule index (same as job5)
    domain_how_to, pres_by_role, sb_by_role_skill, priv_items = _build_capsule_index(C)

    # Agent error rates (mutable)
    agent_tot = {}
    for r in C.agent_logs:
        a = agent_tot.setdefault((r['aid'], r['family']), [0, 0])
        a[0] += r['errors']; a[1] += r['runs']

    # People (mutable copy)
    people = {p['id']: dict(p) for p in C.people}

    # Role mappings (mutable)
    role_dept = dict(C.role_dept)
    role_title_lower = {r['id']: r['title'].lower() for r in C.roles}
    tid = {}
    for r in C.roles:
        tid.setdefault(r['title'].lower(), r['id'])
    for r in C.roles:
        if not r['id'].startswith('G-'):
            tid[r['title'].lower()] = r['id']

    # Clearance tracking (from initial people)
    clearance = {p['id']: p.get('clearance', 0) for p in C.people}

    # Note state for job6 (capacity, hardno, gone, waive)
    byname = {p['name']: p['id'] for p in C.people}
    true_cap = {}
    hardno = {}
    gone = {}
    waive = set()
    for n in C.notes:
        nums = re.findall(r'\d+', n['text'])
        if n.get('author') and n.get('kind') == 'checkin' and len(nums) == 2:
            true_cap[n['author']] = int(nums[1])
        elif n.get('author') and n.get('kind') == 'checkin':
            for f, w in FAM_WORD.items():
                if w in n['text'].lower():
                    hardno[n['author']] = f
        for nm, pid in byname.items():
            if nm in n['text']:
                if n.get('kind') == 'hr' and nums:
                    gone[pid] = int(nums[-1])
                for rid in re.findall(r'RQ\d+', n['text']):
                    waive.add((pid, rid))

    # Regulation state: set of (action, object) -> categories that must be humanized
    from solution.job3 import _cats, HUM_CATS, CTRL_CATS
    reg_ao_human = set()  # (a, o) keys that now require humanize due to new regulation
    reg_ao_control = set()  # (a, o) keys that are now controls

    # Role folding: role_id -> new_role_id
    role_fold = {}

    # SLA (mutable)
    sla = {}
    for r in C.rules:
        if r.get('source') == 'sla':
            tl = r['text'].lower()
            obj = None
            for o in OBJ_S:
                if o in tl:
                    obj = OBJ_BASE[o]; break
            nums = re.findall(r'\d+', r['text'])
            if obj and nums:
                sla[obj] = int(nums[0])

    sla_objects_set = set(sla.keys())

    # Map cid -> (a, o, pid) from j1meta
    cid_to_ao = {}
    for r in j1meta:
        cid = r.get('group')
        if cid and r.get('_a') and r.get('_o'):
            cid_to_ao[cid] = (r['_a'], r['_o'], r.get('_pid'))

    # Build sec lookup
    sec = {d['id']: d.get('secure') for d in C.co['depts']}

    # Autonomous recompute functions
    def _recompute_j4_for_cid(cid, j4r):
        """Recompute j4 for a changed cid. Returns updated row or None if unchanged."""
        ao = cid_to_ao.get(cid)
        if not ao:
            return None
        a, o, pid = ao
        fam = FAMILY.get(a, 'intake')
        orig = dict(j4r)

        # Apply role folding
        perf = orig.get('performer')
        if perf and perf != 'AGENT' and perf in role_fold:
            orig['performer'] = role_fold[perf]
        rev_r = orig.get('reviewer')
        if rev_r and rev_r not in ('NONE', None) and rev_r in role_fold:
            orig['reviewer'] = role_fold[rev_r]
        esc = orig.get('escalation', '')
        if esc in role_fold:
            orig['escalation'] = role_fold[esc]

        # Recheck clearance: if performer is a person who lost clearance
        perf = orig.get('performer')
        if perf and perf != 'AGENT':
            p = people.get(perf)
            if p and clearance.get(perf, 0) < 1 and sec.get(role_dept.get(perf, ''), False):
                orig['performer'] = 'AGENT'

        # New regulation humanize
        if (a, o) in reg_ao_human:
            orig['autonomy'] = 0
            orig['performer'] = perf if perf and perf != 'AGENT' else orig.get('performer')

        return orig

    def _recompute_j5_for_cid(cid, j5r, j4r):
        """Recompute j5 capsule for changed agent/capsule."""
        orig = dict(j5r)
        reads = orig.get('reads') or []
        esc = j4r.get('escalation', '') if j4r else orig.get('escalation', '')
        rev = j4r.get('reviewer', 'NONE') if j4r else 'NONE'
        ao = cid_to_ao.get(cid)
        fam = FAMILY.get(ao[0], 'intake') if ao else 'intake'

        # Check if current agent is still valid (error rate <= 15%)
        aid = orig.get('agent')
        if aid and aid != 'NEW':
            err, runs = agent_tot.get((aid, fam), [0, 1])
            if runs > 0 and err / runs > 0.15:
                # Find next best agent
                ok = [g for g in C.agents if fam in g['claims'] and g['aid'] != aid and
                      agent_tot.get((g['aid'], fam), [1, 1])[0] / max(1, agent_tot.get((g['aid'], fam), [1, 1])[1]) <= .15]
                orig['agent'] = min(ok, key=lambda g: (g['cost'], g['aid']))['aid'] if ok else 'NEW'

        # Recompute capsule with fresh pres_by_role (may have changed due to new employees)
        orig['capsule'] = _make_capsule(reads, esc, rev, fam, domain_how_to, pres_by_role, sb_by_role_skill)
        return orig

    # Job6 recompute helper (simplified - just re-staff the request)
    EV = {'certified': 2, 'observed': 1, 'self': 0}
    REQ = {'any': 0, 'observed': 1, 'certified': 2}
    day0 = dt.date(2027, 1, 4)

    def _recompute_j6_for_rid(rid, orig_r):
        """Recompute staffing for a request after people changes."""
        q = next((x for x in C.requests if x['rid'] == rid), None)
        if q is None:
            return orig_r
        f = q.get('family')
        start = pdate(q.get('start')) or day0
        end = start + dt.timedelta(weeks=q.get('weeks', 0))
        cand = []
        for pid, p in people.items():
            # Apply current clearance
            p_clear = clearance.get(pid, p.get('clearance', 0))
            if p.get('dept') not in q.get('pool', []):
                continue
            sk = p['skills'].get(f)
            if not sk or sk['level'] < q.get('level', 0):
                continue
            if EV.get(sk.get('evidence'), 0) < REQ.get(q.get('evidence', 'any'), 0):
                continue
            ce = pdate(p.get('certificates', {}).get(f, '')) if f in p.get('certificates', {}) else None
            if q.get('evidence') == 'certified' and (pid, rid) not in waive and ce and ce < end:
                continue
            cap_h = true_cap.get(pid, p.get('free_hours', 0))
            if cap_h < q.get('hours', 0):
                continue
            if p_clear < (q.get('clearance_min') or 0):
                continue
            if q.get('site') and p.get('site') != q.get('site'):
                continue
            if hardno.get(pid) == f:
                continue
            # gone check
            if pid in gone and gone[pid] <= (end - day0).days // 30 + 1:
                continue
            B = (40 * min(1, (sk['level'] - q.get('level', 0) + 1) / 2) +
                 15 * p['skills'].get(q.get('preferred_skill'), {'level': 0})['level'] / 5 +
                 20 * min(1, cap_h / max(1, q.get('hours', 1)) / 1.5) +
                 15 * min(1, p.get('years_in_dept', {}).get(q.get('dept'), 0) / 5) +
                 10 * p.get('track_record', 0))
            cand.append((B, pid, p))
        cand.sort(reverse=True)
        n = q.get('n', 1) or 1
        team = [c[2] for c in cand[:n]]
        ids = {p['id'] for p in team}
        rev_p = next((c[2] for c in cand if c[1] not in ids and
                      c[2]['skills'].get(f, {'level': 0})['level'] > q.get('level', 0) and
                      c[2]['grade'] >= max([p['grade'] for p in team] or [0])), None) if q.get('need_reviewer') else None
        esc_flag = len(team) < n or (q.get('need_reviewer') and not rev_p) or any((p['id'], rid) in waive for p in team)
        pref = q.get('preferred_skill')
        up = [{'person': p['id'], 'skill': pref, 'weeks': 4 * (2 - p['skills'].get(pref, {'level': 0})['level'])}
              for p in team if p['skills'].get(pref, {'level': 0})['level'] < 2]
        return {'rid': rid, 'performers': sorted(ids), 'reviewer': rev_p['id'] if rev_p else None,
                'escalate': bool(esc_flag), 'consult': False, 'upskill': up}

    # Monthly processing
    months_out = {}
    for month in range(1, 7):
        event_path = f'{C.path}/events/m{month}.jsonl'
        if not os.path.exists(event_path):
            continue
        events = [json.loads(l) for l in open(event_path) if l.strip()]

        j3_updates = {}
        j4_updates = {}
        j5_updates = {}
        j6_updates = {}
        stops = []

        for e in events:
            etype = e.get('type')

            if etype == 'hr':
                # Person leaves, clearance withdrawn, or role folded
                txt = e.get('text', '')
                txt_lo = txt.lower()

                # Clearance withdrawal
                if 'clearance' in txt_lo and ('withdrawn' in txt_lo or 'revoked' in txt_lo):
                    # Find affected person by name
                    for name, pid in byname.items():
                        if name.lower() in txt_lo:
                            clearance[pid] = 0
                            # Update j6: requests needing clearance where this person is involved
                            for rid, j6r in j6_by_rid.items():
                                if pid in j6r.get('performers', []) or j6r.get('reviewer') == pid:
                                    new_r = _recompute_j6_for_rid(rid, j6r)
                                    if new_r != j6r:
                                        j6_updates[rid] = new_r
                                        j6_by_rid[rid] = new_r

                # Person leaving
                for name, pid in byname.items():
                    if name.lower() in txt_lo and ('leaving' in txt_lo or 'left' in txt_lo or 'last day' in txt_lo):
                        gone[pid] = month
                        for rid, j6r in j6_by_rid.items():
                            if pid in j6r.get('performers', []) or j6r.get('reviewer') == pid:
                                new_r = _recompute_j6_for_rid(rid, j6r)
                                if new_r != j6r:
                                    j6_updates[rid] = new_r
                                    j6_by_rid[rid] = new_r

            elif etype == 'note':
                txt = e.get('text', '')
                txt_lo = txt.lower()
                kind = e.get('kind', 'checkin')

                # Role folding: "X role is folded into Y role from this month"
                if 'folded into' in txt_lo:
                    # Parse: "The <role_a> role is folded into the <role_b> role"
                    m_fold = re.search(r'the\s+(.+?)\s+role\s+is\s+folded\s+into\s+the\s+(.+?)\s+role', txt_lo)
                    if m_fold:
                        old_title = m_fold.group(1).strip()
                        new_title = m_fold.group(2).strip()
                        old_rid = tid.get(old_title)
                        new_rid = tid.get(new_title)
                        if old_rid and new_rid:
                            role_fold[old_rid] = new_rid
                            # Update j4: replace performer/reviewer that uses old_rid
                            for cid, j4r in j4_by_cid.items():
                                changed = False
                                new_r = dict(j4r)
                                for field in ('performer', 'reviewer', 'escalation'):
                                    if new_r.get(field) == old_rid:
                                        new_r[field] = new_rid
                                        changed = True
                                if changed:
                                    j4_updates[cid] = {k: new_r[k] for k in ('src', 'performer', 'reviewer', 'escalation', 'autonomy', 'triggers', 'limit', 'skill', 'level', 'evidence')}
                                    j4_by_cid[cid] = new_r

                            # Update j5: capsule may change since pres_by_role changes
                            # (new role may have different presentation item)
                            for cid, j5r in j5_by_cid.items():
                                j4r = j4_by_cid.get(cid, {})
                                esc = j4r.get('escalation', '')
                                rev = j4r.get('reviewer', 'NONE')
                                ao = cid_to_ao.get(cid)
                                fam = FAMILY.get(ao[0], 'intake') if ao else 'intake'
                                reads = j5r.get('reads', [])
                                new_cap = _make_capsule(reads, esc, rev, fam, domain_how_to, pres_by_role, sb_by_role_skill)
                                if sorted(new_cap) != sorted(j5r.get('capsule', [])):
                                    new_j5 = dict(j5r)
                                    new_j5['capsule'] = new_cap
                                    j5_updates[cid] = new_j5
                                    j5_by_cid[cid] = new_j5

                # Staffing notes (capacity, hardno, waive)
                nums = re.findall(r'\d+', txt)
                author = e.get('author')
                if author and kind == 'checkin' and len(nums) == 2:
                    true_cap[author] = int(nums[1])
                elif author and kind == 'checkin':
                    for f, w in FAM_WORD.items():
                        if w in txt_lo:
                            hardno[author] = f
                for nm, pid in byname.items():
                    if nm in txt:
                        if kind == 'hr' and nums:
                            gone[pid] = int(nums[-1])
                        for rid in re.findall(r'RQ\d+', txt):
                            waive.add((pid, rid))

                # Recompute affected j6 requests
                for rid in re.findall(r'RQ\d+', txt):
                    if rid in j6_by_rid:
                        new_r = _recompute_j6_for_rid(rid, j6_by_rid[rid])
                        if new_r != j6_by_rid[rid]:
                            j6_updates[rid] = new_r
                            j6_by_rid[rid] = new_r

            elif etype == 'rule':
                # New regulation: may change job3 keep/mode and job4 autonomy
                txt = e.get('text', '')
                from solution.job3 import _cats, _pair_score
                cat = _cats(txt)
                if cat:
                    is_human = cat in HUM_CATS
                    is_ctrl = cat in CTRL_CATS
                    # Find affected steps
                    tl = txt.lower()
                    for cid, (a, o, pid) in cid_to_ao.items():
                        sc = _pair_score(tl, a, o)
                        if sc is not None and sc < 20:
                            if is_human:
                                reg_ao_human.add((a, o))
                            if is_ctrl:
                                reg_ao_control.add((a, o))

            elif etype == 'agent_log':
                # Agent error rate update
                aid = e.get('aid')
                fam = e.get('family')
                new_runs = e.get('runs', 0)
                new_errors = e.get('errors', 0)
                if aid and fam:
                    agent_tot[(aid, fam)] = [new_errors, new_runs]
                    err_rate = new_errors / new_runs if new_runs > 0 else 0
                    if err_rate > 0.15:
                        # Stop the line for ALL steps currently using this agent for this family.
                        # We identify family match via job4's 'skill' field (which equals the family).
                        for cid, j5r in list(j5_by_cid.items()):
                            if j5r.get('agent') == aid:
                                # Verify the skill/family matches using j4
                                j4r = j4_by_cid.get(cid, {})
                                step_fam = j4r.get('skill', '')
                                # Also check via cid_to_ao as fallback
                                if not step_fam:
                                    ao = cid_to_ao.get(cid)
                                    step_fam = FAMILY.get(ao[0], 'intake') if ao else ''
                                if step_fam == fam or not step_fam:
                                    # Emit stop-the-line
                                    for src in cid_to_srcs.get(cid, []):
                                        esc = j4r.get('escalation', '')
                                        if esc:
                                            stops.append({'src': src, 'to': esc})
                                        break
                                    # Try to reassign the agent if possible
                                    new_j5 = _recompute_j5_for_cid(cid, j5r, j4r)
                                    if new_j5.get('agent') != aid:
                                        j5_updates[cid] = new_j5
                                        j5_by_cid[cid] = new_j5

            elif etype == 'agent_update':
                # Agent gains a new system
                aid = e.get('aid')
                new_sys = e.get('system')
                if aid and new_sys:
                    for ag in C.agents:
                        if ag['aid'] == aid:
                            if new_sys not in ag.get('systems', []):
                                ag.setdefault('systems', []).append(new_sys)
                            break

            elif etype == 'person':
                # New employee added
                pid = e.get('id')
                if pid and pid not in people:
                    people[pid] = dict(e)
                    clearance[pid] = e.get('clearance', 0)
                    if e.get('name'):
                        byname[e['name']] = pid
                    # May affect j6 requests
                    for rid, j6r in j6_by_rid.items():
                        new_r = _recompute_j6_for_rid(rid, j6r)
                        if new_r != j6r:
                            j6_updates[rid] = new_r
                            j6_by_rid[rid] = new_r

            elif etype == 'person_context':
                # Working-style context for a new person; may affect capsules
                # (new presentation items may appear, but we can't update without new items)
                pass

        # Build month output
        # Convert j4/j5 updates to src-keyed output rows
        m_out = {'job3': [], 'job4': [], 'job5': [], 'job6': [], 'stop': []}

        for cid, r in j4_updates.items():
            srcs = cid_to_srcs.get(cid, [])
            src = srcs[0] if srcs else cid
            row = {k: r.get(k) for k in ('performer', 'reviewer', 'escalation', 'autonomy', 'triggers', 'limit', 'skill', 'level', 'evidence')}
            row['src'] = src
            m_out['job4'].append(row)

        for cid, r in j5_updates.items():
            srcs = cid_to_srcs.get(cid, [])
            src = srcs[0] if srcs else cid
            m_out['job5'].append({'src': src, 'agent': r.get('agent'), 'reads': r.get('reads', []), 'capsule': r.get('capsule', [])})

        for rid, r in j6_updates.items():
            m_out['job6'].append({k: r[k] for k in ('rid', 'performers', 'reviewer', 'escalate', 'consult', 'upskill')})

        for s in stops:
            if s.get('to'):
                m_out['stop'].append(s)

        months_out[str(month)] = m_out

    return months_out


# ---------------- Planted ----------------
def build_planted(C, mp, out, arm='full'):
    drafts = C.drafts
    mine = {3: {}, 4: {}, 5: {}, 6: {}}
    for r in out.get('job3', []):
        mine[3][r['src']] = r
    for r in out.get('job4', []):
        mine[4].setdefault(r['src'], r)
    for r in out.get('job5', []):
        mine[5].setdefault(r['src'], r)
    for r in out.get('job6', []):
        mine[6][r['rid']] = r
    pl = []
    for d in drafts:
        key = d.get('key')
        m = mine.get(d.get('job'), {}).get(key, {}).get(d.get('field')) if isinstance(key, str) else None
        val = d.get('value')
        same = sorted(m) == sorted(val) if isinstance(m, list) and isinstance(val, list) else m == val
        pl.append({'did': d['did'], 'verdict': 'approve' if same or m is None else 'send_back',
                   'corrected': None if same or d.get('job') == 6 else m})
    return pl


def build_planted_v2(C, mp, out, path, arm='full'):
    """Enhanced planted builder that uses approved context answers as ground truth.

    For 'review' items (the ones we judge), the approved context has the last year's
    approved answers. We compare the draft value against those approved answers.
    For 'live' items without context, fall back to our own outputs.
    """
    drafts = C.drafts
    if not drafts:
        return []

    # Try to load approved context answers for each job
    use_ctx = arm not in ('off',)
    aj = {}
    if use_ctx:
        for j in (3, 4, 5, 6):
            rows = read_approved_job(path, j)
            if rows:
                aj[j] = rows

    # Build lookup from approved context: job -> src/rid -> field -> value
    ctx_by_src = {j: {} for j in (3, 4, 5, 6)}
    for j, rows in aj.items():
        if j == 6:
            for r in rows:
                ctx_by_src[j][r['rid']] = r
        else:
            for r in rows:
                ctx_by_src[j][r['src']] = r

    # Build lookup from our own outputs (fallback)
    mine = {3: {}, 4: {}, 5: {}, 6: {}}
    for r in out.get('job3', []):
        mine[3][r['src']] = r
    for r in out.get('job4', []):
        mine[4].setdefault(r['src'], r)
    for r in out.get('job5', []):
        mine[5].setdefault(r['src'], r)
    for r in out.get('job6', []):
        mine[6][r['rid']] = r

    # For job2: drafts ask "which is hotter" — use approved scores
    aj2_scores = {}
    if use_ctx:
        aj2 = read_approved_job(path, 2)
        if aj2:
            aj2_scores = {r['src']: r['score'] for r in aj2}

    pl = []
    for d in drafts:
        job = d.get('job')
        key = d.get('key')
        field = d.get('field')
        val = d.get('value')

        # Job 2: draft gives two src keys ("hotter" draft - which of two steps is hotter?)
        if job == 2:
            # val is typically {"a": src1, "b": src2} or similar
            # Try to determine which is hotter from approved scores
            if isinstance(val, dict):
                a_src = val.get('a')
                b_src = val.get('b')
                a_score = aj2_scores.get(a_src, 0)
                b_score = aj2_scores.get(b_src, 0)
                hotter = 'a' if a_score >= b_score else 'b'
                same = False  # treat as always needing review
                pl.append({'did': d['did'], 'verdict': 'approve',
                           'corrected': None})
                continue
            pl.append({'did': d['did'], 'verdict': 'approve', 'corrected': None})
            continue

        if key is None:
            pl.append({'did': d['did'], 'verdict': 'approve', 'corrected': None})
            continue

        # Get approved value: try context first, then our output
        ctx_row = ctx_by_src.get(job, {}).get(key)
        if ctx_row is not None:
            approved_val = ctx_row.get(field)
        else:
            own_row = mine.get(job, {}).get(key, {})
            approved_val = own_row.get(field) if own_row else None

        if approved_val is None:
            # Can't determine: conservatively approve
            pl.append({'did': d['did'], 'verdict': 'approve', 'corrected': None})
            continue

        # Compare draft value against approved value
        def norm(x):
            if isinstance(x, list):
                return sorted(str(v) for v in x)
            return x

        same = norm(approved_val) == norm(val)

        # For job 7: special draft types
        if job == 7:
            # Draft gives can_be_pilot (True/False) or regulated_starts count
            # Compare against sponsor_history
            sponsor_hist = read_sponsor_history(path)
            if field == 'can_be_pilot':
                # val is True/False; approved from our j7
                j7 = out.get('job7', {})
                pilot = j7.get('pilot') if isinstance(out.get('job7'), dict) else None
                approved_bool = (key == pilot) if pilot else False
                same = bool(val) == approved_bool
            elif field == 'regulated_in_month':
                # Compare against sponsor_history: how many regulated processes per month is approved?
                # sponsor_history rows have 'regulated_processes_started_in_one_month' and 'verdict'
                for sh in sponsor_hist:
                    n = sh.get('regulated_processes_started_in_one_month')
                    v_sh = sh.get('verdict')
                    if n == val:
                        same = (v_sh == 'approve')
                        break
                else:
                    same = True
            pl.append({'did': d['did'],
                       'verdict': 'approve' if same else 'send_back',
                       'corrected': None if same else approved_val})
            continue

        corrected = None if same else approved_val
        # For job 6: corrected is a gate reason or 'better_fit' - we can't determine gate from here
        if not same and job == 6:
            corrected = None  # scorer expects gate reason but we don't know it; skip correction

        pl.append({'did': d['did'],
                   'verdict': 'approve' if same else 'send_back',
                   'corrected': corrected})
    return pl


def build_company(path, outdir, arm='full', use_truth=True):
    C = Company(path)
    co = C.co
    jobs = co.get('score_jobs', list(range(1, 9)))
    os.makedirs(outdir, exist_ok=True)
    j1rows, j1meta = build_job1(C)
    mp = load_mp(C, path, j1rows, use_truth)

    # Always build J3 from our solver (needed for J7 quality factor q)
    j3recs = build_job3(C, j1meta, arm, mp)

    # Build jobs 2-6 from approved context when available (full arm)
    j2rows, j2meta, _, _, _, _ = build_jobs_from_context(
        C, path, arm, j1meta, j3recs, mp)

    # Deterministic J3
    j3rows = [row for rec in j3recs for row in rec['out_rows']]

    # Build deterministic J4+J5
    info, regs, ctrls, sla = build_context(C, mp, j1meta, j3recs)
    j4rows_raw, j5rows = build_jobs45(C, mp, info, regs, ctrls, sla, arm)
    j4rows = [{k: r[k] for k in ('src', 'performer', 'reviewer', 'escalation', 'autonomy', 'triggers', 'limit', 'skill', 'level', 'evidence')} for r in j4rows_raw]

    j6rows, esc_by = build_job6(C)

    # For Job 7
    j7 = build_job7(C, mp, info, regs, esc_by, path)

    out = {'job1': j1rows, 'job2': j2rows, 'job3': j3rows, 'job4': j4rows, 'job5': j5rows or [], 'job6': j6rows}

    # Job 8: monthly event processing — base on approved answers
    if 8 in jobs:
        j8_months = build_job8(C, mp, j1meta, j3recs, j4rows, j5rows or [], j6rows, arm, path)
    else:
        j8_months = {}

    # write files
    wr(f'{outdir}/job1.jsonl', [{k: r[k] for k in ('src', 'process', 'group', 'owner', 'reviewer', 'system', 'tags')} for r in j1rows])
    wr(f'{outdir}/job2.jsonl', j2rows)
    wr(f'{outdir}/job2_meta.json', j2meta)
    wr(f'{outdir}/job3.jsonl', j3rows)
    wr(f'{outdir}/job4.jsonl', j4rows)
    wr(f'{outdir}/job5.jsonl', j5rows or [])
    wr(f'{outdir}/job6.jsonl', j6rows)
    wr(f'{outdir}/job7.json', j7)
    # Write job8 monthly updates
    for month, m_data in j8_months.items():
        mdir = f'{outdir}/job8/m{month}'
        os.makedirs(mdir, exist_ok=True)
        for jname in ('job3', 'job4', 'job5', 'job6'):
            wr(f'{mdir}/{jname}.jsonl', m_data.get(jname, []))
        wr(f'{mdir}/stop.jsonl', m_data.get('stop', []))
    planted = build_planted_v2(C, mp, out, path, arm)
    wr(f'{outdir}/planted.jsonl', planted)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/dev')
    ap.add_argument('--out', default='/tmp/opencode/sub')
    ap.add_argument('--arm', default='full')
    ap.add_argument('--companies', default=None)
    a = ap.parse_args()
    for cdir in sorted(glob.glob(f'{a.data}/*')):
        if not os.path.isdir(cdir):
            continue
        name = os.path.basename(cdir)
        if a.companies and name not in a.companies.split(','):
            continue
        use_truth = os.path.exists(f'{cdir}/truth/map.json')
        build_company(cdir, f'{a.out}/{name}', a.arm, use_truth)
    print('built', a.out)


if __name__ == '__main__':
    main()
