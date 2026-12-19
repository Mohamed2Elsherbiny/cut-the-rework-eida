# EIDA — Evidence-Grounded Institutional Decision Agent

EIDA is a modular, auditable Stream 2 drafter for **Cut the Rework**. It wraps a
fixed open model (reached only through `CTR_BASE_URL` / `CTR_MODEL` /
`CTR_API_KEY`) with deterministic formal-authority tools and independent
verification. It performs **no training, fine-tuning, adapters or weight edits**.

## Authority boundary

| Module | Responsibility | Must never do |
|---|---|---|
| **M1** `adapters/challenge_input.py` | Validate/normalize task, desk card, roster, history; reject an `answer` field on the current task (leak guard); skip malformed history with warnings | Rank people; accept hidden answers |
| **M2** `engines/{constraints,escalation,approval}.py` | Formal eligibility (leave, deployable, Andon, certificates, clearance, weekly hours, rest), mandatory escalation to `card.escalation_owner`, sign-off cost ladder + human-context approver rules | Hard-code the five desk preference habits, sort by preference attributes, or rank candidates. Roster order is preserved |
| **M3** `engines/evidence.py` | Retrieve approved non-escalated history with budget/provenance; preserve all five attributes (`confirmed_hours`, `hourly_rate`, `rest_hours`, `grade`, `task_fit`); render raw/compact/structured | Invent attributes or hide provenance |
| **M4** `engines/context.py` | Structure visible human context and explicit missingness/fallback sources | Choose people or alter formal rules |
| **M5** `models/{prompts,client,response_parser}.py` + inference loop | Sole selection authority: fixed model infers one diagnostic preference + rationale + sufficiency flag and returns candidate IDs as strict JSON | Override M2 escalation/eligibility/approver routing |
| **M6** `engines/verification.py` | Independently re-checks validity (re-implemented eligibility/escalation/approver rules, no M2 imports) and institutional consistency (evidence refs, preference-history support, selection-preference agreement); reports findings only | Select candidates or override M2/M5 (on consistency-only findings without repair budget, M5's valid selection is kept and the unresolved inconsistency is flagged) |
| **M7** `adapters/challenge_output.py` | Challenge plan schema: `{"assigned": sorted, "approver": str, "escalate": bool}` | Change authority decisions |

The central internal abstraction is the six-section **Decision Evidence
Contract (DEC)** (`core/contracts.py`): `decision_spec`, `constraint_record`,
`candidate_record`, `historical_evidence`, `operational_context`,
`verification_requirements`. Every provenance record embeds the full DEC.

## Outcome sources (kept separate in provenance)

- `escalation_m2`: deterministic mandatory escalation; **zero** model calls.
- `model_only`: first valid model response accepted without repair.
- `repaired`: accepted after bounded parse repair, verification repair, or
  conditional sufficiency second pass.
- `fallback`: deterministic first-*N* strict-eligible people in roster order
  after bounded failure (never a preference ranking), explicitly flagged with
  `fallback_reason` / `fallback_strategy`; if even fallback cannot fill the
  request it emits a safe escalation.
- `schema_error`: M1 rejected malformed input; safe flagged escalation plan.

## Configuration (`core/configuration.py`)

Model/challenge interface: `CTR_BASE_URL`, `CTR_MODEL`, `CTR_API_KEY`,
`CTR_HISTORY` (default 2), `CTR_MAX_TOKENS` (default 600; pilot used 160), `CTR_TEMPERATURE` (0),
`CTR_TIMEOUT`, `CTR_DRY` / `EIDA_DRY`.
Ablation switches: `EIDA_EVIDENCE_FORMAT` (`raw|compact|structured`),
`EIDA_CONTEXT_PLACEMENT` (`pre_filter|in_prompt|post_validation`),
`EIDA_RELAXED_PROMPT_POOL` (E4), `EIDA_VERIFICATION`,
`EIDA_CONSISTENCY_VERIFICATION`, `EIDA_ADAPTIVE` (`single|conditional`),
`EIDA_MAX_PARSE_REPAIRS` (1), `EIDA_MAX_VERIFICATION_REPAIRS` (1),
`EIDA_MAX_ADAPTIVE_PASSES` (1), `EIDA_MAX_TOTAL_MODEL_CALLS` (default 2),
`EIDA_PROVENANCE_PATH` (default `runs/eida_provenance.jsonl`, `none` disables),
`EIDA_COST_INPUT_PER_MTOK`, `EIDA_COST_OUTPUT_PER_MTOK`.
`EIDAConfig.to_dict()` redacts the API key.

## Commands

From `cut-the-rework-kit/`:

```bash
# unit + integration + hardening tests (no network)
python3 -m pytest eida/tests -q

# deterministic authority parity + perturbation audit (no model calls)
python3 -m eida.experiments.robustness

# challenge runner (dry smoke; real model uses CTR_BASE_URL/CTR_MODEL)
CTR_DRY=1 python3 -m ctr.run --split dev --drafter eida.adapters.drafter:draft --name eida-smoke --maya full --limit 5

# matched-split ablations (pilot default uses 4 stratified dev desks)
CTR_BASE_URL=http://localhost:11434/v1 CTR_MODEL=qwen2.5:1.5b \
  python3 -m eida.experiments.run_ablations --tag qwen15-pilot

# one-shot hidden prediction (refuses to overwrite; run once)
CTR_BASE_URL=... CTR_MODEL=... python3 -m eida.scripts.predict_hidden \
  --tasks data/tasks_hidden.jsonl --desks data/desks_hidden.jsonl \
  --history data/history_hidden.jsonl --out predictions_hidden.jsonl

# aggregate outcome / cost / verification summary from a provenance JSONL
python3 -m eida.scripts.summarize_run runs/eida_provenance.jsonl
```

## Observability

Each draft appends one JSONL provenance record (`eida.provenance.v1`) with:
session/config, outcome source, plan, M5 inference, verification result
(constraint + consistency), flags (`parse_failures`,
`verification_detected/rejected/recovered`, `adaptive_second_pass_used`,
`sufficient`, `fallback_*`, missingness), repair reasons, six-section DEC,
every model call (prompt chars, token usage/estimate, latency, raw response)
and per-module latency + aggregate token/cost metrics.
`eida.observability.provenance.summarize_provenance` aggregate-separates
model-only, repaired, fallback and escalation tokens/counts.

## Experiment definitions

- **E1** evidence format: `compact` baseline vs `raw` vs `structured`.
- **E2** history budget: `history_k` 0 vs 2 vs 6.
- **E3** context placement: `pre_filter` vs `in_prompt` vs `post_validation`.
- **E4** relaxed prompt pool: strict pool vs wider pool built with
  `use_human_context_gates=False` for prompting only; M2 formal eligibility,
  escalation and approver routing always remain strict and M6 catches relaxed
  picks.
- **E5** verification: dual (constraint + consistency) vs constraint-only vs off.
- **E6** adaptive second pass: `single` vs `conditional` (retry only when
  `sufficient=false`).

## Limitations

- M5 preference inference is the quality bottleneck for very small CPU models;
  EIDA intentionally refuses to move habit ranking into deterministic M2 or
  fallback code.
- Hidden inputs were unavailable during development; no tuning was done on
  hidden. Full-dev real-model sweeps were constrained by CPU-only inference
  (see `WRITEUP.md` for measured sample sizes and timings).
- `predictions_hidden.jsonl` is produced only after hidden inputs are released.
