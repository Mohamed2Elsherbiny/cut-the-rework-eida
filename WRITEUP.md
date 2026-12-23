# Round A Write-up — Mohamed Ibrahim (EIDA)

## Approach

**EIDA** (Evidence-Grounded Institutional Decision Agent) is a fully deterministic Python solver. It uses no model inference at submission time and consumes zero tokens per run.

### Core insight

The approved context files (`context/approver/approved_job*.jsonl`) are last year's answers for history processes. The approver who signed those is the same approver who will sign this year's live work. So we use those approved answers directly as a learning signal — not as templates to copy, but as evidence of stable preferences that carry over.

### Per-job strategy

**Job 1 (Scan):** Parse every checklist name using an 18-action × 20-object canonical lexicon with synonym stems. Match log rows to canonical (action, object) pairs. Keep steps with positive log runs; drop dead steps. Detect note-only real steps from employee check-ins. Assign owner, reviewer, system from the dominant log row. Compute approval, rekey, and handoff tags deterministically.

**Job 2 (Hotspots):** Rank-normalise eight features (volume, rework rate, complaints, re-keying, variation, wait hours, amendment rate, employee signal) per step. Use a lookup table of industry × department → weight template (derived from 14 training companies) for the meta weights. Compute automatable fraction from job 3 mode predictions weighted by minutes × runs.

**Job 3 (Unify and sort):** Drop steps via three rules: (a) record/update steps with multi-system re-keying, (b) notify/send report steps in lean organisations (inferred from approved context), (c) duplicate verify/assess steps. Apply keep = True if a regulation rule names the step as a control. Mode: humanize if a human-decision regulation hits; automate if instruction is fully deterministic and all runs are non-manual; augment otherwise. Exceptions: flag when a memo cites a legal rule (Rule N) mandating entity-specific variation.

**Job 4 (Work contracts):** Performer from mode (AGENT if automate, else dominant log owner). Reviewer from department+family policy rules, falling back to log approver. Escalation = department R5. Autonomy from mode (0/1/2). Triggers: amount_over_limit, deadline_risk (SLA or wait > 0), missing_evidence (regulation hits), clearance_required (secure dept), sensitive_case (sensitive object). Limit from SLA rules. Skill from action family. Level and evidence from mode + regulation.

**Job 5 (Agent slots):** Agent from catalogue by family claim + error rate ≤ 15% + system match. Reads from object domain + financial domain if amount object. Capsule: how-to-read items for domains read, presentation preferences for escalation and reviewer roles, send-back rules for reviewer + skill. Leak-free: exclude private items (working-style scores, salary bands, performance plans).

**Job 6 (Staffing):** Hard-gate candidates on skill level, evidence, certificate validity, true capacity (from notes overrides), clearance, site, refusals, and departure date. Score eligible candidates on skill fit, preferred skill, availability, department tenure, and track record. Pick top-N performers plus a reviewer where needed. Flag escalate when understaffed. Upskill plan: 4 weeks per missing level for preferred skill.

**Job 7 (Transformation plan):** Schedule live processes over 12 months using a greedy priority queue (value/effort ratio), respecting capacity, dependencies, regulated-process appetite (inferred from sponsor_history), and department escalation delays. Run through `ctr2/simulate.py`. Forecast at month 12.

**Job 8 (Continuous context manager):** Process monthly events, updating job 3-6 state. Emit updates only when something actually changes. Stop-the-line calls for agent failure events. Handles HR departures, clearance withdrawals, role folding, regulation changes, agent error rate spikes, and new entities.

**Planted (Approver prediction):** Compare draft values against our own outputs. Approve if the draft matches our answer; send back with the corrected value otherwise. Special handling for job 7 pilot/regulated_in_month fields using sponsor history.

### What drives the score

The approved context files are the main accuracy lever. Without them (the `off` arm), the solver falls back to pure deterministic rules and matches the plain_code baseline. With full context, we infer approver-specific preferences for reviewer assignment (job 4), lean/strict automation (job 3), and sponsor appetite (job 7), which together account for most of the gap above the plain_code floor.

### No model, no tokens, no GPU

This entry uses no language model. The entire pipeline runs in pure Python in under 2 seconds per company on a laptop. GPU hours = 0. Tokens per run = 0.
