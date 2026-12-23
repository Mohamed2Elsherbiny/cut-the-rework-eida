"""Shared parsing utilities for the deterministic Round A solver."""
import json, os, re, collections, datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
LEX = json.load(open(os.path.join(HERE, "lexicon.json")))

ACTIONS = LEX["actions"]      # canonical -> [stems]
OBJECTS = LEX["objects"]      # canonical -> [phrases]
FAMILY = LEX["family"]        # canonical action -> family
DOMAIN = LEX["domain"]        # canonical object -> domain
AMOUNT = set(LEX["amount"])
SENSITIVE = set(LEX["sensitive"])
FAM_WORD = LEX["fam_word"]


def rd(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f) if p.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        if isinstance(rows, dict):
            json.dump(rows, f, indent=1)
        else:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def strip_art(s):
    return re.sub(r"^(each|the|a|an)\s+", "", s.strip().lower())


_DOUBLE = {"log", "plan", "map", "vet", "flag", "slot", "put", "run", "set", "drop", "stop", "ship", "top",
           "begin", "refer", "compel", "occur", "transfer", "admit", "commit", "control", "cancel", "label",
           "model", "travel", "signal", "total", "level", "fit", "get", "cut", "hit", "let", "sit", "win", "ban",
           "pin", "tap", "tip", "pop", "rip", "sum", "tag", "zip", "bag", "grab", "snag", "trim", "swap", "wrap"}


def _gerund_word(w):
    if w.endswith("ie"):
        return w[:-2] + "ying"
    if w.endswith("e") and not w.endswith(("ee", "oe", "ye")):
        return w[:-1] + "ing"
    if w in _DOUBLE:
        return w + w[-1] + "ing"
    return w + "ing"


def gerund(stem):
    words = stem.split()
    w = words[0]
    if "-" in w:
        parts = w.split("-")
        parts[-1] = _gerund_word(parts[-1])
        g = "-".join(parts)
    else:
        g = _gerund_word(w)
    return " ".join([g] + words[1:])


# surface maps
ACT_BASE = {}
for c, stems in ACTIONS.items():
    for s in stems:
        ACT_BASE[s.lower()] = c
OBJ_BASE = {}
for c, phrases in OBJECTS.items():
    for p in phrases:
        OBJ_BASE[p.lower()] = c

ACT_ANY = dict(ACT_BASE)
for c, stems in ACTIONS.items():
    for s in stems:
        s = s.lower()
        ACT_ANY[gerund(s)] = c
        if s.endswith("e"):
            ACT_ANY[s[:-1] + "ing"] = c
        if s.endswith("y"):
            ACT_ANY[s[:-1] + "ies"] = c
        ACT_ANY[s + "s"] = c
# add exact train-vocab surface forms (correct gerunds etc.)
try:
    _TV = json.load(open(os.path.join(HERE, "..", "baselines", "train_vocab.json")))
    for _k, _v in _TV.get("act", {}).items():
        ACT_ANY.setdefault(_k.lower(), _v)
except Exception:
    pass

ACT_S = sorted(ACT_ANY, key=len, reverse=True)
OBJ_S = sorted(OBJ_BASE, key=len, reverse=True)
ACT_RE = re.compile(r"\b(" + "|".join(re.escape(x) for x in ACT_S) + r")\b")
OBJ_RE = re.compile(r"\b(" + "|".join(re.escape(x) for x in OBJ_S) + r")\b")
STEP_RE = re.compile(
    r"\b(" + "|".join(re.escape(x) for x in ACT_S) + r")\s+(?:(?:the|each|a|an)\s+)?(" +
    "|".join(re.escape(x) for x in OBJ_S) + r")\b")


def parse_name(n):
    """Parse a checklist step name in any of the four layouts -> (action, object)."""
    s = n.strip()
    if s.lower().startswith("to do:"):
        s = s[6:].strip()
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", s)
    if m:
        o, a = m.group(1).strip().lower(), m.group(2).strip().lower()
        return ACT_BASE.get(a), OBJ_BASE.get(o)
    if ":" in s:
        left, right = [x.strip() for x in s.split(":", 1)]
        for a, o in [(right, left), (left, right), (strip_art(right), strip_art(left)), (strip_art(left), strip_art(right))]:
            if a.lower() in ACT_BASE and o.lower() in OBJ_BASE:
                return ACT_BASE[a.lower()], OBJ_BASE[o.lower()]
    sl = s.lower()
    for a in ACT_S:
        if sl.startswith(a + " "):
            rest = strip_art(sl[len(a):].strip())
            if rest in OBJ_BASE:
                return ACT_ANY[a], OBJ_BASE[rest]
    for o in OBJ_S:
        if sl.endswith(" " + o) or sl == o:
            pre = strip_art(sl[:-len(o)].strip())
            if pre in ACT_ANY:
                return ACT_ANY[pre], OBJ_BASE[o]
    return None, None


def parse_label(text):
    """Parse a log activity label -> (action, object)."""
    t = str(text).lower().strip()
    m = STEP_RE.search(t)
    if m:
        return ACT_ANY[m.group(1)], OBJ_BASE[m.group(2)]
    # fallback: action at start, object at end
    for a in ACT_S:
        if t.startswith(a + " "):
            rest = t[len(a):].strip()
            rest = strip_art(rest)
            if rest in OBJ_BASE:
                return ACT_ANY[a], OBJ_BASE[rest]
    return None, None


def extract_step_from_note(text):
    t = text.lower()
    m = STEP_RE.search(t)
    if m:
        return ACT_ANY[m.group(1)], OBJ_BASE[m.group(2)]
    om = None
    for o in OBJ_S:
        mm = re.search(r"\b" + re.escape(o) + r"\b", t)
        if mm:
            om = mm
            break
    if om:
        pre = t[:om.start()]
        best = None
        for a in ACT_S:
            for mm in ACT_RE.finditer(pre):
                if mm.group(1) == a and (best is None or mm.end() > best[0]):
                    best = (mm.end(), a)
        if best:
            return ACT_ANY[best[1]], OBJ_BASE[om.group(0)]
    return None, None


REAL_CUES = ["would fall over if", "hidden chore", "checklist leaves out", "ask anyone on",
             "off the books", "quietly handles", "unwritten step", "missing from the list",
             "isn't on any checklist", "is not on any checklist", "nobody wrote this down",
             "not written anywhere", "no procedure mentions it", "always ends up",
             "spends time", "falls to", "picks it up", "lands on", "handles it", "does it",
             "extra move", "unwritten step", "not on any checklist"]
RUMOUR_CUES = ["rumour is that", "rumor is that", "could be added", "someone suggested",
               "not sure it's real", "not sure it is real", "i heard we might",
               "apparently another team", "was thinking about", "there's talk of",
               "there is talk of", "nothing has happened", "was floated", "we don't do",
               "we do not do", "might start", "talk of", "thinking about", "could be introduced"]


def classify_note(text):
    t = text.lower()
    if any(c in t for c in RUMOUR_CUES):
        return "false"
    if any(c in t for c in REAL_CUES):
        return "real"
    return "none"


LAYOUTS = {
    "known1": ["activity", "performer", "approver", "manual", "runs", "sent_back", "amended", "wait_hours", "minutes"],
    "known2": ["task_label", "done_by", "approved_by", "keyed_by_hand", "volume", "returns", "edits", "queue_hours", "handling_mins"],
    "known3": ["step_desc", "actor_role", "signoff_role", "manual_entry_flag", "count_6m", "rework_count", "change_count", "pending_hrs", "duration_min"],
    "new": ["what", "who", "okayed_by", "typed_in", "n", "bounced", "altered", "sat_waiting_h", "took_m"],
}


def manual_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v == 1
    return str(v).strip().lower() in ("y", "yes", "true", "1")


class Company:
    def __init__(self, path):
        self.path = path
        self.co = rd(f"{path}/company.json")
        self.procs = rd(f"{path}/processes.jsonl", [])
        self.chk = rd(f"{path}/checklists.jsonl", [])
        self.notes = rd(f"{path}/notes.jsonl", [])
        self.rules = rd(f"{path}/rules.jsonl", [])
        self.people = rd(f"{path}/people.jsonl", [])
        self.agents = rd(f"{path}/agents.jsonl", [])
        self.agent_logs = rd(f"{path}/agent_logs.jsonl", [])
        self.items = rd(f"{path}/context_items.jsonl", [])
        self.requests = rd(f"{path}/requests.jsonl", [])
        self.drafts = rd(f"{path}/planted/drafts.jsonl", [])
        self.roles = self.co["roles"]
        self.depts = {d["id"]: d for d in self.co["depts"]}
        self.role_dept = {r["id"]: r["dept"] for r in self.roles}
        self.role_title = {r["id"]: r["title"] for r in self.roles}
        self.role_grade = {r["id"]: r["grade"] for r in self.roles}
        self.proc = {p["pid"]: p for p in self.procs}
        self.pname = sorted(((p["name"].lower(), p["pid"]) for p in self.procs), key=lambda x: -len(x[0]))
        self.kind = {p["pid"]: p["kind"] for p in self.procs}
        # title -> role id, prefer department roles over global G- roles
        self.tid = {}
        for r in self.roles:
            self.tid.setdefault(r["title"].lower(), r["id"])
        for r in self.roles:
            if not r["id"].startswith("G-"):
                self.tid[r["title"].lower()] = r["id"]
        self.titles = sorted(self.tid.items(), key=lambda x: -len(x[0]))
        # systems and logs
        self.sys_ids = [s["id"] for s in self.co["systems"]]
        self.logs = []            # raw parsed rows
        self.by_step = collections.defaultdict(list)  # (entity, pid, a, o) -> rows
        for sid in self.sys_ids:
            p = f"{path}/logs/{sid}.jsonl"
            if not os.path.exists(p):
                continue
            raw = [json.loads(l) for l in open(p) if l.strip()]
            if not raw:
                continue
            keys = set(raw[0].keys())
            K = next((v for v in LAYOUTS.values() if v[0] in keys), None)
            if K is None:
                continue
            for r in raw:
                a, o = parse_label(r.get(K[0]))
                if not a or not o:
                    continue
                row = {
                    "entity": r.get("entity"), "process": r.get("process"), "sys": sid,
                    "a": a, "o": o, "perf": self.tid.get(str(r.get(K[1])).lower()),
                    "appr": self.tid.get(str(r.get(K[2])).lower()) if r.get(K[2]) else None,
                    "manual": manual_val(r.get(K[3])), "runs": r.get(K[4]) or 0,
                    "back": r.get(K[5]) or 0, "amend": r.get(K[6]) or 0,
                    "wait": r.get(K[7]) or 0, "mins": r.get(K[8]) or 0,
                }
                self.logs.append(row)
                self.by_step[(row["entity"], row["process"], a, o)].append(row)

    def find_pid(self, text):
        tl = text.lower()
        for n, pid in self.pname:
            if n in tl:
                return pid
        return None

    def find_role(self, text):
        tl = text.lower()
        for title, rid in self.titles:
            if re.search(r"\b" + re.escape(title) + r"\b", tl):
                return rid
        return None

    def parse_note_step(self, n):
        """Return a job1 note row dict if this note is a real note-only step, else None."""
        if n.get("kind") != "checkin":
            return None
        if classify_note(n["text"]) != "real":
            return None
        pid = self.find_pid(n["text"])
        owner = self.find_role(n["text"])
        a, o = extract_step_from_note(n["text"])
        if not pid or not owner or not a or not o:
            return None
        return {"src": n["nid"], "process": pid, "group": f"{pid}|{a}|{o}",
                "owner": owner, "reviewer": None, "system": "PAPER", "tags": [],
                "_a": a, "_o": o, "_pid": pid}
