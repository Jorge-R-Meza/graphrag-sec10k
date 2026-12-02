# GraphRAG 10-K

A fork of [microsoft/graphrag](https://github.com/microsoft/graphrag) tuned for building
knowledge graphs from SEC 10-K filings and answering cross-document questions over them. It
talks to language models through [LiteLLM](https://docs.litellm.ai/), so any provider
LiteLLM supports works; the sample workspace is configured for
[OpenRouter](https://openrouter.ai/) and embeds locally.

Upstream documentation applies to everything not listed below:
[microsoft.github.io/graphrag](https://microsoft.github.io/graphrag).

## What this fork changes

Indexing pipeline, all configured in [my-project/settings.yaml](my-project/settings.yaml):

- **Two-phase graph extraction.** Phase 1 extracts entities across the corpus. Phase 2
  extracts relationships per chunk with the known entity names in the prompt, over one or
  more passes, each relationship opening with a predicate label from a fixed list. Endpoints
  the model never declared as entities are classified inline or promoted afterwards.
  Configured under `extract_graph` (`two_phase`, `relationship_passes`, `max_gleanings`,
  `inline_endpoint_classification`, `variant`, `pass_entity_list`).
- **Capped entity list.** `entity_list_max` gives each chunk the entity names that occur in
  it plus the nearest others by embedding, instead of the full corpus-wide list.
- **Spelling-variant merge.** `merge_name_variants` renames titles that differ only by case,
  spacing, punctuation or a legal suffix to one representative before the cross-chunk merge,
  so the merged entity is summarised once from all of its descriptions.
- **Filer self-references.** `filer_alias_file` maps each document to its filer, so "the
  Company" resolves to the actual filer during extraction.
- **Scoped facts.** Entity descriptions are summarised with each fragment tagged by its
  source document (for example `AAPL FY2025`), and conflicting values are emitted as claims
  scoped to the document. Configured under `scoped_facts`.
- **Document-scoped communities.** Community detection runs per document group (for example
  per filer) rather than over the merged graph. Configured under
  `document_scoped_communities`.
- **Entity alias and analog resolution.** Two optional workflows after extraction: one
  applies a YAML mapping of known aliases (`resolve_entity_aliases`), the other proposes
  near-duplicates by embedding similarity and has the model adjudicate them. Both are off in
  the sample workspace.
- **Resumable builds.** Per-item pickle checkpoints (`checkpoints`) let an interrupted build
  re-send only what did not finish; a failed call is never frozen as a result.
- **Sample builds.** `chunking.max_total_chunks` and `max_chunks_per_document` index a
  subset of the chunks with the same chunk ids as a full build.
- **Local embeddings.** A `sentence_transformers` embedding provider (default model
  `BAAI/bge-m3`) runs on CPU with no API calls.

Querying:

- **Hop engine.** [my-project/query/hop/v4.py](my-project/query/hop/v4.py) answers a
  question by walking the graph one action at a time (search, visit, filter edges, read the
  source text, set queries over typed relationships) against a rubric of evidence the answer
  needs. [my-project/hop_ui.py](my-project/hop_ui.py) is a chat UI over it.
- **Query logs.** Every hop question is written under `<index>/query_runs/` with each model
  call: prompt, reply, action and observation.
- **Pipeline visualizer.** [pipeline-viz/](pipeline-viz) is a Streamlit app that follows a
  chunk through the build and walks through logged hop runs step by step.

The stock local, global, DRIFT and basic search methods are unchanged and still work.

## Quickstart

Requirements: Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-packages
cp my-project/.env.example my-project/.env   # then paste your OpenRouter key into it
uv run python my-project/scripts/build_index.py
```

Six 10-K filings (AAPL, AVGO, CRUS, QCOM, QRVO, SWKS) are included under
`my-project/input/` as plain text. A full build makes several thousand model calls and took
about 30 to 45 minutes with the configured model; set `concurrent_requests` and the retry
settings in `my-project/settings.yaml` to match your account. To try the pipeline on a few
chunks first:

```bash
uv run python my-project/scripts/build_index.py --limit-chunks 16
```

Ask a question with the hop engine (run from `my-project/`):

```bash
uv run python -m query.hop.v4 "Which filers name the same wafer foundry as a supplier?"
uv run python -m query.hop.v4 --pq6      # a question from the built-in suite
```

Or with the stock search methods:

```bash
uv run python my-project/run_graphrag.py query --root my-project --method global \
    --query "Which filers report supply concentration risk?"
```

To use another provider, change `model_provider` and `model` on the completion model in
`my-project/settings.yaml`. LiteLLM sends the request as `model_provider/model`.

[my-project/README.md](my-project/README.md) records how the workspace got to its current
recipe: what was tried, what was measured and what was removed.

## Repository layout

| Path | Contents |
| --- | --- |
| `packages/graphrag` | The GraphRAG library and CLI, including the pipeline changes above |
| `packages/graphrag-llm` | Model layer: LiteLLM completion and embedding providers, local embeddings, retry, rate limiting, cache |
| `packages/graphrag-*` | Upstream support packages (storage, vectors, cache, chunking, input, common) |
| `my-project/` | The 10-K workspace: settings, prompts, inputs, build scripts, the hop engine, tests |
| `my-project/experiments/sec10k_pred/` | A committed reference index of the six filings (tables only; rebuild its vector store with `my-project/scripts/rebuild_lancedb.py`) |
| `pipeline-viz/` | Build lineage and hop-run visualizer, with its own `requirements.txt` |
| `docs/` | Upstream documentation site sources |
| `tests/` | Unit, integration and smoke tests from upstream plus tests for the new operations |

## Development

```bash
uv run pytest tests/unit                 # library tests
cd my-project && uv run pytest tests     # workspace tests (hop engine, query log)
```

`hop_ui.py` needs `streamlit`, which is not a dependency of this repository; the visualizer
installs its own environment from `pipeline-viz/requirements.txt`.

## Changes from the first public version

The first version of this repository was a separate port of the same pipeline. This version
replaces it with the implementation the pipeline was developed on:

- The sample workspace moved from `ragtest/` to `my-project/`, and some `extract_graph`
  keys changed; `my-project/settings.yaml` is the reference.
- Removed: the circuit breaker and `graphrag index --deadline`, the `ragtest/q_autorun.py`
  evaluation runner, and the PDF table extraction and MarkItDown export scripts. They remain
  in the git history.

## License and attribution

MIT, as upstream. Microsoft's copyright notice is retained in [LICENSE](LICENSE); changes in
this fork are copyright their respective authors under the same license.
