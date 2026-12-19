# EIDA — Cut the Rework Stream 2 submission

Evidence-Grounded Institutional Decision Agent (EIDA): a fixed open model
(`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0, no adapter) surrounded by deterministic
formal-authority tools and independent verification. See [`WRITEUP.md`](WRITEUP.md)
for the method, results, limitations and declared tools.

## Submission contents

| Path | What |
|---|---|
| `run.json` | Organiser rerun config: `drafter: "drafter:draft"`, `history: 2`, `maya: "full"`, no adapter |
| `compute.json` | Model, licence, GPU type/hours, measured tokens per plan |
| `WRITEUP.md` | One-page write-up |
| `drafter.py` | Entry point `drafter:draft`, delegates to `eida.adapters.drafter:draft` |
| `eida/` | Drafter implementation, tests, experiment scripts and `predict_hidden.py` |
| `ctr/`, `baselines/` | Starter-kit runner/scorer and Maya baselines (unchanged) |
| `runs/<name>/summary.json` | Dev runs: `eida-dev-dry-{off,on,full}` (240 tasks each, deterministic dry/no-model) and `eida-ablation-qwen15-*` (real-model pilot, 2–4 tasks) |
| `data.tgz` | Starter-kit train/dev data archive, for reproducing dev runs (`tar xzf data.tgz`) |

`predictions_hidden.jsonl` is intentionally absent from this pre-release repo by
organiser arrangement; the hidden inputs are released Sunday 12:00 UK and the
organisers run this commit once on their L4.

## How to rerun

The drafter reaches the model only through `CTR_BASE_URL` (OpenAI-compatible
`/chat/completions`), `CTR_MODEL` and optional `CTR_API_KEY`:

```bash
export CTR_BASE_URL=http://<model-host>:8000/v1
export CTR_MODEL=Qwen/Qwen2.5-1.5B-Instruct
# export CTR_API_KEY=...            # only if your server requires one

tar xzf data.tgz                     # provides data/ for dev runs
python3 -m ctr.run --split dev --drafter drafter:draft --name eida-repro --maya full
```

`run.json` already carries the same `drafter`, `history` (`2`), `maya` (`full`) and
`base_model` values used for the submitted entry. For a one-shot hidden pass once
hidden inputs are available:

```bash
python3 -m eida.scripts.predict_hidden \
  --tasks data/tasks_hidden.jsonl --desks data/desks_hidden.jsonl \
  --history data/history_hidden.jsonl --out predictions_hidden.jsonl
```

Local tests (standard library plus pytest, no network):

```bash
python3 -m pytest eida/tests -q
```
