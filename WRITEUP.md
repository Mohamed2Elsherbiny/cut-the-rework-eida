# EIDA — Evidence-Grounded Institutional Decision Agent (Stream 2)

## What I built

EIDA is a modular, auditable Stream 2 drafter under `eida/`, wired into the original
challenge contracts (`ctr/run.py`, `ctr/score.py`, baselines untouched). Every decision is
assembled through a typed six-section Decision Evidence Contract (DEC):
`decision_spec`, `constraint_record`, `candidate_record`, `historical_evidence`,
`operational_context`, `verification_requirements`.

- **M1 Decision Interface** validates/normalizes task, desk card, roster and history, and
  refuses a task that carries an `answer` field (hidden-oracle leak guard).
- **M2 Constraint Authority** deterministically enforces formal eligibility (leave,
  deployable, Andon, certificates, clearance, weekly hours, rest), mandatory escalation to
  `card.escalation_owner` (including defence `duty_officer`), and sign-off routing (cost
  ladder + out-of-hours/headcount/consult context rules). It does **not** rank candidates or
  encode the five desk preference habits; roster order is preserved.
- **M3 Evidence Engine** retrieves approved non-escalated history with an explicit budget,
  preserves all five attributes (`confirmed_hours`, `hourly_rate`, `rest_hours`, `grade`,
  `task_fit`) and provenance refs, and renders `raw`/`compact`/`structured` evidence.
- **M4 Context Engine** structures human context (`off`/`on`/`full`) and flags missing data
  and fallback sources explicitly.
- **M5 Inference** is the sole people-selection authority: a fixed open model reads the DEC
  and returns strict JSON (`inferred_preference`, `evidence_refs`, `assigned`, `rationale`,
  `sufficient`, optional `confidence`). Strict parsing is followed by bounded parse repair,
  optional sufficiency second pass, and independent verification feedback.
- **M6 Independent Verification** separately re-implements constraint validity (no M2
  imports) and checks institutional consistency (evidence refs resolvable, preference
  supported by history, selection agrees with the claimed preference; unknown labels are
  allowed as `unknown`, not coerced into a habit). It reports findings only and never selects.
- **M7 Output/Observability** emits the exact challenge plan schema, appends JSONL
  provenance with the full DEC, every model call/token/latency, per-module latency, and flags
  `outcome_source` as `model_only`, `repaired`, `fallback`, `escalation_m2` or `schema_error`
  so model-only, repair-assisted and deterministic-fallback results stay separate.

**Authority & leakage check:** deterministic escalation bypasses the model entirely; M2
contains no habit ranking/sorting/tie-breakers; M5 alone selects; M6 only verifies; M1
rejects answer leakage; no tuning touched hidden inputs.

## Results

Reference dev runs (`ctr.run`, full arm): `policy_only` 30.83% right first time;
`maya_staffing` 42.50% (`--maya on`) / 46.25% (`--maya full`); `maya_llm` dry 46.25%;
diagnostic `solution.habit_drafter` ceiling 60.83% (`off`) / 89.17% (`on`) / 100% (`full`,
not an eligible entry).

**Deterministic authority and robustness (dev + train, `runs/eida-robustness/summary.json`):**
5,040 task-arm checks against `ctr/score.py` (including 300 full-context defence tasks):
zero eligibility, escalation, escalation-owner, approver or independent-M6 mismatches;
528/528 history records ingested; malformed inputs, answer leakage, prompt-injection notes,
adversarial ineligible model picks, missing-context arms, E4 relaxed prompt pool and
determinism checks all passed. Unit/integration/hardening suite: **55 tests passed**.

**Real fixed-model dev pilot (Qwen2.5-1.5B-Instruct, Apache-2.0, temperature 0, history 2,
4 stratified dev tasks across civilian + defence desks, CPU):**

| Condition | Correct | Outcome sources | Tokens/plan | Latency/task | Verification detect/reject/recover |
|---|---|---|---|---|---|
| Baseline (compact, k=2, pre_filter, dual verify, single, max 1 call) | 0/4 | 2 model_only, 2 fallback | 1,603 | 24.1 s | 2 / 2 / 0 (both consistency fails) |
| E1 `raw` evidence | 0/4 | 4 fallback | 2,077 | 36.4 s | 0 / 0 / 0 |
| E1 `structured` evidence | 0/4 | 2 model_only, 2 fallback | 1,743 | 26.6 s | 2 / 2 / 0 |
| E2 history k=0 | 0/4 | 1 model_only, 3 fallback | 994 | 13.9 s | 1 / 1 / 0 |
| E3 context in_prompt (+ relaxed pool) | 0/4 | 1 model_only, 3 fallback | 1,851 | 31.4 s | 2 / 2 / 0 (one constraint fallback) |
| E3 context post_validation (+ relaxed pool) | 0/4 | 2 model_only, 2 fallback | 1,619 | 24.3 s | 2 / 2 / 0 |
| E4 relaxed prompt pool | 0/4 | 2 model_only, 2 fallback | 1,622 | 10.6 s* | 2 / 2 / 0 |
| E5 constraint-only verification | 0/4 | 1 model_only, 3 fallback | 1,607 | 17.9 s | 0 / 0 / 0 (consistency skipped) |
| E5 verification off | 0/4 | 2 model_only, 2 fallback | 1,598 | 10.4 s* | 0 / 0 / 0 |
| E6 conditional adaptive (max 2 calls) | 0/4 | 4 repaired | 3,314 | 23.5 s | 4 / 4 / 0 |
| Repair pilot (max 2 calls, single) | 0/4 | 4 repaired | 3,316 | 26.1 s | 4 / 4 / 0 |
| Context arm `off` (2 tasks, max 2 calls) | 0/2 | 2 repaired | 3,294 | 40.4 s | — |
| Context arm `on` (2 tasks, max 2 calls) | 0/2 | 1 repaired, 1 fallback | 3,159 | 38.0 s | — |
| Context arm `full` (2 matched tasks, max 2 calls) | 0/2 | 2 repaired | 3,160 | 25.3 s | — |

\*Pilot calls used `max_tokens=160` for CPU feasibility; the submitted default cap is
600, so organiser L4 tokens/plan may be higher. `off`/`on`/`full` rows use 2 matched
tasks (`D037-T014`, `D043-T024`); `full` reuses the matched `repair_pilot` records.
Latency on CPU varied with warm-cache/scheduling; it is not used to rank conditions.
The two baseline `model_only` plans were formally valid but carried
`consistency_unresolved_failure=true`; the `sufficient` flag was `true` on all
pilot responses, so E6's conditional sufficiency pass never fired. The repair
pilot repaired schema/constraint failures into valid plans (4/4) at roughly
double the tokens, but consistency still failed 4/4 (`recovered=0`). The
pilot's deterministic contract runs (`runs/eida-dev-dry-{off,on,full}`, clearly
labelled dry/no-model runs: 240 dev tasks each) show escalation accuracy 80.43%
(`off`) and 100% (`on`/`full`) with zero model tokens, matching the reference
Maya/habit context pattern (habit diagnostic 60.83% → 89.17% → 100%; Maya
staffing 42.50% → 46.25%).

The honest headline: EIDA's authority, parsing, verification and provenance behave as
designed, but with a small CPU model the M5 preference inference was wrong on all 4 pilot
tasks (it often guessed "most rested" and sometimes ignored headcount). This is a model
capability limit, not hidden by making fallback preference-aware. Full-dev real-model sweeps
were not feasible in the session CPU budget: each model call took roughly 24–37 seconds.

## What worked / what didn't

- **Worked:** separating formal authority from preference inference; 100% parity on
  eligibility/escalation/approver routing and independent verification; defence escalation
  ownership; strict JSON parsing + bounded repair + explicit sufficiency flag; explicit
  missingness; provenance separation of model/repaired/fallback; deterministic tests.
- **Didn't:** Qwen2.5-0.5B failed strict schema/evidence compliance too often; Qwen2.5-1.5B
  followed JSON schema better but mis-inferred the habit and sometimes emitted wrong counts
  or relaxed/historical IDs. `raw`/`structured` evidence consumed more tokens (and `raw`
  produced more fallbacks) without helping this small model. A deterministic fallback that
  reproduced the five habits would be a hidden oracle and was deliberately not implemented.
- **Not run:** hidden test (released Sunday 12:00 UK; no hidden inputs or tuning available);
  full-dev real-model scoring and organiser L4 timing.

## Tools declared

The model makes one OpenAI-compatible `POST {CTR_BASE_URL}/chat/completions` request per
inference attempt through `CTR_MODEL`/`CTR_API_KEY` (no other external APIs, no web search,
no code execution, no training, LoRA, adapters or weight edits). Scaffold tools the model
indirectly relies on: M1 schema/leak validation; M2 date/certificate/clearance/rest/hours
eligibility, escalation and cost-ladder approver calculator; M3 history retrieval and
provenance-preserving renderers; M4 context/missingness structuring; M6 independent
constraint and consistency verification; M7 plan schema validation and JSONL provenance.
Standard library only.

## Cost / compute

Local CPU only: `train_gpu_hours = 0.0`, `eval_gpu_hours = 0.0` (no GPU; `gpu: "none"`).
`compute.json` records the fixed model, Apache-2.0 licence and measured pilot
tokens/plan: 3,316 tokens/task for the bounded 2-call default configuration
(1,603 tokens/task for the one-call baseline) with history 2 and `max_tokens` 160;
`run.json` points the organiser runner at `drafter:draft` with `history: 2`,
`maya: "full"` and no adapter. Scaffolding latency is ~20 ms/task; model calls dominate.
Per the organiser's pre-release arrangement, this repo omits `predictions_hidden.jsonl`;
the hidden run is executed once by the organisers on the submitted commit, exactly like
the finalist rerun. For local use, `python3 -m eida.scripts.predict_hidden` (which
refuses to overwrite an existing file) runs one EIDA orchestrator pass per hidden task
with no `ctr.run` review-loop feedback, reading `history: 2` and `maya: "full"` from
`run.json`; the drafter entry does the same, so the organiser L4 rerun is
reproducibility-matched. Predictions are intentionally not fabricated here because
hidden inputs are unavailable before Sunday 12:00 UK.
