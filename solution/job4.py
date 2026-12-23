"""Job 4: contract fields per kept step."""
import json, re, collections, sys, glob
sys.path.insert(0, '.')
from solution.common import Company, parse_name, LEX

AMOUNT = set(LEX['amount'])
SENS = set(LEX['sensitive'])
FAMILY = LEX['family']
ACT = LEX['actions']
OBJ = LEX['objects']
HUM_CATS = {'forbids_leaving', 'not_delegated', 'personally', 'human_decision',
            'named_human', 'reserved', 'compulsory', 'named_control', 'control_register'}
FAM_WORDS = {'approval': ['approval'], 'exception_handling': ['exception handling'],
             'intake': ['intake'], 'verification': ['verification'],
             'calculation': ['calculation'], 'communication': ['communication'],
             'reconciliation': ['reconciliation'], 'scheduling': ['scheduling'],
             'data_entry': ['data entry']}


def parse_policy(C):
    pol = {}
    for r in C.rules:
        if r['source'] != 'policy':
            continue
        t = r['text'].lower()
        dept = None
        for d in C.co['depts']:
            if d['name'].lower() in t:
                dept = d['id']
                break
        fam = None
        for f, ws in FAM_WORDS.items():
            if any(w in t for w in ws):
                fam = f
                break
        role = None
        best = 0
        for rr in C.roles:
            ti = rr['title'].lower()
            if ti in t and len(ti) > best:
                role = rr['id']
                best = len(ti)
        if dept and fam and role:
            pol[(dept, fam)] = role
    return pol


def parse_sla(C):
    sla = {}
    for r in C.rules:
        if r['source'] != 'sla':
            continue
        tl = r['text'].lower()
        m = re.search(r'(\d+)\s*-\s*hour', tl) or re.search(r'within\s+(\d+)\s+hours?', tl)
        if not m:
            continue
        hrs = int(m.group(1))
        best = None
        blen = 0
        for canon, stems in OBJ.items():
            for stem in stems:
                if stem in tl and len(stem) > blen:
                    best = canon
                    blen = len(stem)
        if best:
            sla[best] = hrs
    return sla


def build_job4(C, mp, j3_rows, j1_rows):
    srcs_by_cid = collections.defaultdict(list)
    for x in C.chk:
        cid = mp['src'].get(x['src'])
        if cid is not None:
            srcs_by_cid[cid].append(x['src'])
    owner_by_src = {}
    rev_by_src = {}
    for r in j1_rows or []:
        if r.get('src'):
            owner_by_src[r['src']] = r.get('owner')
            rev_by_src[r['src']] = r.get('reviewer')
    pol = parse_policy(C)
    sla = parse_sla(C)
    rows = []
    for jr in j3_rows:
        cid = jr['cid']
        md = mp['cid'][cid]
        if md['kind'] != 'live' or not jr['keep']:
            continue
        srcs = jr.get('srcs') or srcs_by_cid.get(cid, [])
        pid = jr['pid']
        dept = C.proc[pid]['dept']
        o = jr['o']
        mode = jr['mode']
        fam = FAMILY.get(jr.get('a'))
        # performer
        if mode == 'automate':
            performer = 'AGENT'
        else:
            owners = [owner_by_src.get(s) for s in srcs if owner_by_src.get(s)]
            c = collections.Counter(owners)
            performer = c.most_common(1)[0][0] if c else 'NONE'
        # reviewer
        if fam and (dept, fam) in pol:
            reviewer = pol[(dept, fam)]
        else:
            revs = [rev_by_src.get(s) for s in srcs if rev_by_src.get(s)]
            rc = collections.Counter(revs)
            reviewer = rc.most_common(1)[0][0] if rc else 'NONE'
        # escalation
        if performer == 'AGENT' or '-' not in performer:
            esc = dept + '-R5'
        else:
            esc = performer.rsplit('-', 1)[0] + '-R5'
        # autonomy
        if mode == 'humanize':
            autonomy = 0
        elif mode == 'augment':
            autonomy = 1
        else:
            autonomy = 2
        # triggers
        triggers = []
        if o in AMOUNT:
            triggers.append('amount_over_limit')
        if o in SENS:
            triggers.append('sensitive_case')
        if C.depts[dept]['secure']:
            triggers.append('clearance_required')
        if set(jr.get('hum') or []) & HUM_CATS:
            triggers.append('missing_evidence')
        limit = sla.get(o, 0)
        if limit > 0:
            triggers.append('deadline_risk')
        skill = fam if fam else 'NONE'
        if mode == 'humanize':
            evidence = 'certified'
        elif mode == 'augment':
            evidence = 'observed'
        else:
            evidence = 'any'
        level = 2 if mode == 'automate' else 3 if mode == 'augment' else 4
        rows.append({'src': srcs[0] if srcs else jr['cid'], 'cid': cid,
                     'performer': performer, 'reviewer': reviewer, 'escalation': esc,
                     'autonomy': autonomy, 'triggers': triggers, 'limit': limit,
                     'skill': skill, 'level': level, 'evidence': evidence})
    return rows


if __name__ == '__main__':
    from solution.job3 import build_job3
    from solution.job1 import build_job1
    total = 0
    ok = 0
    fok = collections.Counter()
    for c in sorted(glob.glob('data/train/*')) + sorted(glob.glob('data/dev/*')):
        C = Company(c)
        mp = json.load(open(f'{c}/truth/map.json'))
        T3 = json.load(open(f'{c}/truth/job3.json'))
        T4 = json.load(open(f'{c}/truth/job4.json'))
        j3 = build_job3(C, mp, T3)
        j1rows, _ = build_job1(C)
        j4 = build_job4(C, mp, j3, j1rows)
        for r in j4:
            t = T4.get(r['cid'])
            if not t:
                continue
            total += 1
            for f in ('performer', 'reviewer', 'escalation', 'autonomy', 'triggers',
                      'limit', 'skill', 'level', 'evidence'):
                if r[f] == t[f]:
                    fok[f] += 1
            if all(r[f] == t[f] for f in ('performer', 'reviewer', 'escalation', 'autonomy',
                                          'triggers', 'limit', 'skill', 'level', 'evidence')):
                ok += 1
    print('full exact', ok, '/', total)
    for f in ('performer', 'reviewer', 'escalation', 'autonomy', 'triggers', 'limit',
              'skill', 'level', 'evidence'):
        print(f, fok[f], '/', total, round(fok[f] / max(1, total), 3))
