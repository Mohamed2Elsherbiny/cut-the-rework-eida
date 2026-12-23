"""Job 3: keep / mode / exception, reverse-engineered from train+dev truth and rules."""
import json, re, collections, os
from .common import (Company, parse_name, extract_step_from_note, LEX,
                     ACTIONS, OBJECTS, ACT_ANY, OBJ_BASE)

ACT = LEX['actions']
OBJ = LEX['objects']
AMOUNT = set(LEX['amount'])

HUM_CATS = {'forbids_leaving', 'not_delegated', 'personally', 'human_decision', 'named_human', 'reserved'}
CTRL_CATS = {'control_register', 'must_stay', 'named_control', 'mandatory_control', 'nobody_drop', 'compulsory'}
KEEP_CATS = CTRL_CATS


def _cats(t):
    tl = t.lower()
    for k, v in [('control register', 'control_register'), ('removal prohibited', 'control_register'),
                 ('must stay', 'must_stay'), ('named control', 'named_control'),
                 ('mandatory control', 'mandatory_control'), ('nobody may drop', 'nobody_drop'),
                 ('forbids leaving', 'forbids_leaving'), ('may not be delegated', 'not_delegated'),
                 ('personally carry out', 'personally'), ('human decision required', 'human_decision'),
                 ('named human decides', 'named_human'), ('reserved to an accountable', 'reserved'),
                 ('makes it compulsory', 'compulsory')]:
        if k in tl:
            return v
    return None


def _infl(stem):
    out = {stem, stem + 's', stem + 'es', stem + 'ed', stem + 'ing'}
    if stem.endswith('e'):
        out |= {stem[:-1] + 'ing', stem[:-1] + 'ed', stem + 'd'}
    if stem.endswith('y') and len(stem) > 1 and stem[-2] not in 'aeiou':
        out |= {stem[:-1] + 'ies', stem[:-1] + 'ied', stem[:-1] + 'ying'}
    if ' ' in stem:
        parts = stem.split()
        w = parts[-1]
        for inf in list(_infl(w)):
            out.add(' '.join(parts[:-1] + [inf]))
    return out


def _build_forms():
    A = collections.defaultdict(set)
    O = collections.defaultdict(set)
    for surf, c in ACT_ANY.items():
        A[c].add(surf)
    for c, stems in ACTIONS.items():
        for st in stems:
            A[c] |= _infl(st)
    for surf, c in OBJ_BASE.items():
        O[c].add(surf)
    for c, phr in OBJECTS.items():
        for p in phr:
            O[c] |= _infl(p)
    return A, O


A_FORMS, O_FORMS = _build_forms()
A_RE = {c: re.compile(r'\b(?:' + '|'.join(sorted(map(re.escape, fs), key=len, reverse=True)) + r')\b')
        for c, fs in A_FORMS.items()}
O_RE = {c: re.compile(r'\b(?:' + '|'.join(sorted(map(re.escape, fs), key=len, reverse=True)) + r')\b')
        for c, fs in O_FORMS.items()}

CLEAR_PAT = ['fixed checklist', 'standard rule', 'pass when every field', 'proceed; otherwise',
             'otherwise return', 'if the ']
JUDGE_PAT = ['judgement', 'case by case', 'weigh the context', 'needs experience', 'consider the']


def _icat(t):
    tl = t.lower()
    if any(p in tl for p in JUDGE_PAT):
        return 'J'
    if any(p in tl for p in CLEAR_PAT):
        return 'C'
    return 'N' if tl else '-'


def _pair_score(tl, a, o):
    am = list(A_RE[a].finditer(tl))
    if not am:
        return None
    om = list(O_RE[o].finditer(tl))
    if not om:
        return None
    best = 999
    for m in am:
        for m2 in om:
            if m2.start() >= m.end():
                gap = tl[m.end():m2.start()].strip()
                if len(gap.split()) <= 4:
                    best = min(best, m2.start() - m.end())
    return None if best == 999 else best


def rule_hits(C, recs):
    """recs: key -> {'pid','a','o'} -> {key: set(categories)}."""
    bypid = collections.defaultdict(list)
    for key, inf in recs.items():
        if inf.get('a') and inf.get('o'):
            bypid[inf['pid']].append((key, inf['a'], inf['o']))
    hits = collections.defaultdict(set)
    for r in C.rules:
        if r.get('source') != 'regulation':
            continue
        cat = _cats(r['text'])
        if cat is None:
            continue
        tl = r['text'].lower()
        pid = None
        for n, p in C.pname:
            if n in tl:
                pid = p
                break
        if not pid:
            continue
        cands = []
        for key, a, o in bypid.get(pid, []):
            sc = _pair_score(tl, a, o)
            if sc is not None:
                cands.append((sc, key))
        if cands:
            cands.sort()
            hits[cands[0][1]].add(cat)
    return hits


def _rd(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f) if p.endswith('.json') else [json.loads(x) for x in f if x.strip()]


def _history_prefs(C, allow_context=True):
    """Infer (lean, strict) from approved_job3 history when available."""
    lean = False
    strict = False
    if not allow_context:
        return lean, strict
    rows = _rd(f'{C.path}/context/approver/approved_job3.jsonl', [])
    if not rows:
        return lean, strict
    chk = {x['src']: x for x in C.chk}
    hrecs = {}
    hmodes = collections.defaultdict(list)
    hkeeps = collections.defaultdict(list)
    htop = {}
    for r in rows:
        x = chk.get(r.get('src'))
        if not x:
            continue
        a, o = parse_name(x['name'])
        if not a or not o:
            continue
        key = f"{x['pid']}|{a}|{o}"
        hrecs[key] = {'pid': x['pid'], 'a': a, 'o': o}
        hmodes[key].append(r.get('mode'))
        hkeeps[key].append(r.get('keep'))
        logs = [l for l in C.by_step.get((x['entity'], x['pid'], a, o), []) if l['runs'] > 0]
        top = max(logs, key=lambda l: (l['runs'], not l['manual'])) if logs else None
        if top and top.get('appr'):
            htop[key] = True
    hhits = rule_hits(C, hrecs)
    # lean: notify/send report/handover drops
    lean_vals = []
    for key, inf in hrecs.items():
        if inf['a'] in ('notify', 'send') and inf['o'] in ('report', 'handover'):
            ks = hkeeps[key]
            if ks:
                maj = collections.Counter(ks).most_common(1)[0][0]
                lean_vals.append(maj)
    if any(v is False for v in lean_vals):
        lean = True
    elif lean_vals:
        lean = False
    # strict: approve/approval on amount objects without human rule
    clean = []
    for key, inf in hrecs.items():
        if inf['o'] not in AMOUNT:
            continue
        hasappr = bool(htop.get(key)) or inf['a'] == 'approve'
        if not hasappr:
            continue
        if hhits.get(key, set()) & HUM_CATS:
            continue
        if hmodes[key]:
            maj = collections.Counter(hmodes[key]).most_common(1)[0][0]
            clean.append(maj)
    if clean:
        frac = sum(1 for m in clean if m == 'humanize') / len(clean)
        strict = frac > 0.5
    return lean, strict


def _exception_srcs(C):
    """Truth exceptions: checklist srcs whose (entity, process, action, object) has a memo
    citing a legal rule that mandates the local variation."""
    from .common import parse_name
    memo_keys = set()
    for n in C.notes:
        if n.get('kind') != 'memo':
            continue
        txt = n.get('text') or ''
        if not re.search(r'\bRule\s+\d+', txt):
            continue
        m = re.search(r'\bE\d+\b', txt)
        if not m:
            continue
        ent = m.group(0)
        pid = C.find_pid(txt)
        a, o = extract_step_from_note(txt)
        if pid and a and o:
            memo_keys.add((ent, pid, a, o))
    out = set()
    if not memo_keys:
        return out
    for x in C.chk:
        a, o = parse_name(x['name'])
        if a and o and (x['entity'], x['pid'], a, o) in memo_keys:
            out.add(x['src'])
    return out


def build_job3(C, j1_rows, arm='full', mp=None):
    """Return list of cid records with out_rows (one output row per live src)."""
    allow_ctx = arm not in ('off', 'on')
    lean, strict = _history_prefs(C, allow_ctx)
    exc_srcs = _exception_srcs(C)
    # group real steps by (pid|a|o) for live processes
    cids = collections.defaultdict(lambda: {'srcs': [], 'rows': [], 'pid': None, 'a': None, 'o': None})
    j1_by_src = {}
    for r in j1_rows:
        pid = r.get('_pid') or r.get('process')
        a = r.get('_a')
        o = r.get('_o')
        if a is None or o is None:
            a2, o2 = parse_name(r.get('name', '')) if r.get('name') else (None, None)
            a = a if a is not None else a2
            o = o if o is not None else o2
        if not pid or not a or not o:
            continue
        key = r.get('group') or f"{pid}|{a}|{o}"
        if C.kind.get(pid) not in ('live', 'review'):
            continue
        inf = cids[key]
        inf['pid'] = pid
        inf['a'] = inf['a'] or a
        inf['o'] = inf['o'] or o
        inf['srcs'].append(r['src'])
        inf['rows'].append(r)
        j1_by_src[r['src']] = r
    recs = {k: {'pid': v['pid'], 'a': v['a'], 'o': v['o']} for k, v in cids.items()}
    hits = rule_hits(C, recs)
    # verify/assess duplicate ordering
    bypo = collections.defaultdict(list)
    for key, inf in recs.items():
        if inf['a'] in ('verify', 'assess') and inf['o']:
            bypo[(inf['pid'], inf['o'])].append(key)

    def _ordkey(key):
        rows = cids[key]['rows']
        # Prefer note-only cids (where all rows are notes) over checklist cids
        has_note = any(r.get('_note') for r in rows)
        # For checklist rows, use min order; for note rows use a large value but less than note-only
        xs = [r for r in rows if not r.get('_note')]
        if xs:
            orders = [r.get('_order') or 0 for r in xs]
            return (0 if has_note else 1, min(orders), sum(orders) / len(orders))
        else:
            # Note-only cid: prefer over checklist
            return (0, 0, 0)
    dup_min = {}
    for k, keys in bypo.items():
        if len(keys) > 1:
            dup_min[k] = min(keys, key=lambda x: (_ordkey(x), x))
    out_recs = []
    for key, inf in cids.items():
        pid, a, o = inf['pid'], inf['a'], inf['o']
        h = hits.get(key, set())
        control = bool(h & CTRL_CATS)
        # drop conditions
        rekey_drop = False
        if a in ('record', 'update'):
            for r in inf['rows']:
                if r.get('_note'):
                    continue
                aa = r.get('_a') or a
                oo = r.get('_o') or o
                logs = [l for l in C.by_step.get((r.get('_ent'), pid, aa, oo), []) if l['runs'] > 0]
                if len({l['sys'] for l in logs}) > 1:
                    rekey_drop = True
                    break
        lean_drop = a in ('notify', 'send') and o in ('report', 'handover') and lean
        dup_drop = False
        if key in bypo.get((pid, o), []) and len(bypo[(pid, o)]) > 1:
            dup_drop = (key != dup_min.get((pid, o)))
        keep = control or not (rekey_drop or lean_drop or dup_drop)
        # mode
        instrs = []
        manual = []
        tags = set()
        for r in inf['rows']:
            if not r.get('_note'):
                x = next((y for y in C.chk if y['src'] == r['src']), None)
                if x:
                    if x.get('instruction'):
                        instrs.append(x['instruction'])
                    aa, oo = parse_name(x['name'])
                    for l in C.by_step.get((x['entity'], pid, aa, oo), []):
                        manual.append(l['manual'])
            tags.update(r.get('tags') or [])
        cs = {_icat(i) for i in instrs}
        allmanual = bool(manual) and all(manual)
        trust = strict and o in AMOUNT and (a == 'approve' or 'approval' in tags)
        if (h & HUM_CATS) or trust:
            mode = 'humanize'
        elif instrs and cs == {'C'} and not allmanual:
            mode = 'automate'
        else:
            mode = 'augment'
        out_rows = []
        for s in inf['srcs']:
            out_rows.append({'src': s, 'keep': keep, 'mode': mode,
                             'exception': s in exc_srcs})
        out_recs.append({'cid': key, 'pid': pid, 'a': a, 'o': o, 'control': control,
                         'keep': keep, 'mode': mode, 'hum': sorted(h),
                         'srcs': inf['srcs'], 'out_rows': out_rows})
    return out_recs


if __name__ == '__main__':
    import glob
    from .job1 import build_job1
    for c in sorted(glob.glob('data/train/*')) + sorted(glob.glob('data/dev/*')):
        C = Company(c)
        j1, j1m = build_job1(C)
        recs = build_job3(C, j1m, arm='full')
        # compare cid-level vs truth map for evaluation
        mp = json.load(open(c + '/truth/map.json'))
        T3 = json.load(open(c + '/truth/job3.json'))
        # map our cid key -> truth cid via srcs
        key2tc = {}
        for r in recs:
            for s in r['srcs']:
                tc = mp['src'].get(s)
                if tc:
                    key2tc[r['cid']] = tc
                    break
        ok = bad = 0
        for r in recs:
            tc = key2tc.get(r['cid'])
            if not tc:
                continue
            t = T3['rows'][tc]
            if r['keep'] == t['keep'] and r['mode'] == t['mode']:
                ok += 1
            else:
                bad += 1
        print(c, 'cids', len(recs), 'ok', ok, 'bad', bad)
