# pipeline-viz — GraphRAG pipeline lineage visualizer

Follow a chunk (or group of chunks) through the **whole** GraphRAG pipeline —
ingest → chunking → embedding → extraction → summarization → graph →
communities → reports → query retrieval — and see *how the data changes* at
every stage, including the raw LLM intermediates that never reach parquet.

Lives next to [my-project/](../my-project) and reads its index by default,
along with any sibling workspace (`my-project-<name>/`, the same layout over
another corpus).
Companion to `my-project/experiments/graph_explorer.py` (final graph *state*); this app
shows the *transformations* and per-chunk lineage.

## Two layers

1. **Artifact layer** (zero setup): reads any GraphRAG index dir's parquet +
   lancedb. The chunk (`text_units.id` = sha512 of chunk text) is a stable
   spine — every downstream table carries `text_unit_ids` back to it, so
   end-to-end tracing needs no re-run. Default roots: `my-project/` and
   every `my-project-*/` sibling, which surface `output/` (a fresh build),
   `output_sample/` (a chunk-limited build) and the committed 10-K index
   `experiments/sec10k_pred` — labeled
   `<workspace>/<dir>` when more than one root is scanned.
2. **Trace layer** (optional, cache replay at **zero completion spend**):
   `capture/run_capture.py` replays extraction + reports against the
   workspace's own `cache/` inside a disposable copy, with an egress tripwire
   that turns any cache miss into a loud error instead of an API call.
   Captures per-pass raw LLM responses, parser output, merge inputs, report
   input-contexts and exact chunk char offsets into
   `<index>/pipeline_trace/` ([capture/trace_schema.md](capture/trace_schema.md)).

## Run the app

The app has its own venv (Streamlit/plotly are not graphrag deps; the repo
venv is left untouched):

```bash
cd pipeline-viz
uv venv .venv --python 3.12 && uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/streamlit run app.py
```

`.streamlit/config.toml` (committed light theme) is picked up from the cwd,
so run from this directory. Override the scanned roots with
`GRAPHRAG_VIZ_ROOTS=/a:/b` or the sidebar field; any dir holding
`text_units.parquet` up to two levels down is an index.

Views:
- **Overview** — stage cards, per-workflow runtimes (stats.json), corpus flow Sankey.
- **Follow chunks** — the core view: select chunks (table multi-select, search,
  or select-all-in-doc), then nine stage panels trace them end-to-end.
  Panels 4/5/8/9 get raw-LLM detail when a trace sidecar exists.
- **Query trace** — stored retrieval traces: seeds → expansion → context, with
  a "was my selection retrieved?" verdict. Global's report-only provenance is
  labeled, not papered over.

- **Query runs** — the per-question logs written by
  `my-project/query/query_log.py` under `<index>/query_runs/<timestamp>_<label>/`.
  Per question: the expected answer when the suite has one, the model's answer,
  and a "find in context" box that says whether a fact ever reached the model.
  A hop-engine record opens the hop walkthrough (below).

## Hop v4 in the app

The hop engine (`my-project/query/hop/v4.py`) logs every question it runs: the
answer plus one entry per model call. Nothing extra is needed to turn it on;
`--no-log` turns it off.

```bash
cd my-project
uv run --no-sync python -m query.hop.v4 --pq6      # one suite question
uv run --no-sync python -m query.hop.v4 "question" # any question
uv run --no-sync python -m query.hop.v4 --batch    # the suite, one run folder
```

`hop_ui.py` logs too, one run folder per browser session. Each command prints
where the log went (`my-project/output/query_runs/...`). In the app pick that
index (the sidebar shows `query runs ✓`), the **Query runs** view, the run and
a question:

- **Phase strip** — rubric slots, seeds found, the opening query, steps used
  of the budget, and how the run ended (answered, out of steps, empty answer).
- **Seed** and **opening query** panels — what the engine put in front of the
  model before step 1, without a model call.
- **Model calls** — one panel per call. Left: the prompt exactly as sent, with
  a bar showing how its size splits into header, rubric, observations and
  progress text. Right: the thought, the action the engine ran, the
  observation that came back, any engine note (a repeated action it refused,
  an unparseable reply, the stall and out-of-steps prompts) and the rubric
  slots after the step, with the newly filled ones marked.
- **Context window per call** — the prompt size across the run.
- **Find in context** — type the fact the answer needed. In no observation: a
  traversal miss, no action surfaced it. In an observation: the model was
  shown it, so a wrong answer is a reasoning miss.

A slot counts as filled when the model's own COVERAGE line says so; the engine
does not check it against the trail.

## Capture (runs in the graphrag repo venv, from the repo root)

The recipe is declarative in `my-project/settings.yaml`, so there is nothing
to restate: the harness loads the settings file, redirects every writable
path into a temp workspace, disables pickle checkpoints (a stale checkpoint
would restore a chunk without an LLM call, invisibly to the tees) and replays.

```bash
# index replay -> my-project/output/pipeline_trace/{extraction,summarize,reports}.jsonl + chunks.parquet
uv run --no-sync python pipeline-viz/capture/run_capture.py
uv run --no-sync python pipeline-viz/capture/run_capture.py --stages reports --keep-workspace

# chunk-limited sample build: its --limit-chunks knobs are CLI-only, so the
# harness restores them from the index's own build_manifest.json automatically
uv run --no-sync python pipeline-viz/capture/run_capture.py --index my-project/output_sample

# sibling workspace: its own settings.yaml, cache/ and output/ (index defaults to <root>/output)
uv run --no-sync python pipeline-viz/capture/run_capture.py --project-root my-project-2

# retrieval-only query trace (global: zero calls; local/basic: one local bge-m3 embedding)
uv run --no-sync python pipeline-viz/capture/query_capture.py --method local \
    --query "What supply agreements does Skyworks have with Apple?"
```

Config choice (`--config`): the JSON cache is keyed by the model and call
args, so a replay must load the model block the build used.
`settings.validation.yaml` is preferred when present, else `settings.yaml`.
A wrong choice is safe: every call misses and the run aborts with zero spend.

Guarantees & limits:
- `manifest.json.completion_calls_attempted` counts calls the tripwire
  blocked. It patches `litellm.completion/acompletion`; the cache middleware
  returns before it on a hit, so **no request ever reaches a provider**. A
  full-hit replay shows 0.
- Only the non-secret entries of `my-project/.env` are loaded (model name and
  endpoint, which `settings.yaml` reads from the environment); placeholder
  credentials are forced into the process (capture/project.py).
- Replay is whole-corpus (phase-2 prompts embed the corpus-wide entity list) —
  run once per index; CPU-only, a few minutes.
- The real index dir is written only under `pipeline_trace/`; the replay runs
  in a temp copy. Reports replay BEFORE extraction (extraction overwrites the
  workspace's finalized parquets, which would shift report contexts).
- Coverage check: every (entity, chunk) provenance pair should be explained
  by a captured record; renames (self-reference → filer) reduce it and are
  reported, never hidden.
- `manifest.json.build_git_sha` vs `git_sha`: the index's build commit
  (from `output/build_manifest.json`) against the replaying tree — code drift
  is the first suspect on a miss.
- Drift query traces are unsupported (HyDE primer = completion call).

Cache-history caveats the manifest auto-detects (`notes`): uncached report
rebuilds (input contexts still captured; raw outputs live in
`community_reports.parquet`), and parser evolution invalidating phase-2 keys
(phase-1 traces stay complete).

## Tests

```bash
cd pipeline-viz
.venv/bin/python tests/test_m1_smoke.py    # lineage math vs hand-decoded joins (experiments/sec10k_pred)
.venv/bin/python tests/test_app_boot.py    # AppTest over all four views + output_live degraded case + a real hop run when one exists
.venv/bin/python tests/test_query_runs.py  # query_runs/ loaders, find-in-context and the hop walkthrough helpers on synthetic runs
```

Point them elsewhere with `GRAPHRAG_VIZ_INDEX` / `GRAPHRAG_VIZ_DEGRADED_INDEX`.
Lint: covered by the repo's `uv run poe check` (ruff per-file relaxations in
the root pyproject.toml).
