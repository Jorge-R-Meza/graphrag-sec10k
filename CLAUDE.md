# CLAUDE.md

Guidance for Claude / AI coding agents working in this repository. For humans, start with [README.md](README.md) and [DEVELOPING.md](DEVELOPING.md).

## What this repo is

Microsoft **GraphRAG** — a graph-based RAG system. Indexes unstructured text into a knowledge graph (entities, relationships, communities), then serves global / local / DRIFT / basic search queries. Production OSS project, Python `>=3.11,<3.14`, MIT-licensed, versioned with semversioner (current: see `packages/graphrag/pyproject.toml`).

## Monorepo layout

UV workspace. Top-level `pyproject.toml` is `package = false` — it only holds dev deps and `poe` tasks. Each publishable distribution lives under `packages/*`:

| Package | Purpose |
|---|---|
| `packages/graphrag/` | Main package: CLI, public API, indexing pipeline, query engines, data model, prompts |
| `packages/graphrag-llm/` | LLM completion + embedding abstractions; factories for OpenAI / Azure / custom |
| `packages/graphrag-storage/` | `Storage` and `TableProvider` abstractions; file / blob / cosmos / memory backends |
| `packages/graphrag-vectors/` | `VectorStore` abstraction + filter DSL |
| `packages/graphrag-cache/` | Cache backends (noop / memory / JSON) |
| `packages/graphrag-chunking/` | Text chunking strategies |
| `packages/graphrag-input/` | Document readers (CSV, JSON, JSONL, Parquet, text, Markitdown) |
| `packages/graphrag-common/` | Shared config loading + utilities |

**Import gotcha:** the main package is nested at `packages/graphrag/graphrag/` but imports as `from graphrag.api import ...`. Satellite packages import as top-level too: `from graphrag_llm import ...`, `from graphrag_storage import ...`. Never write `from packages.graphrag...`.

## Fast-jump file map

| Need to touch... | Start at |
|---|---|
| CLI commands (Typer app) | [packages/graphrag/graphrag/cli/main.py](packages/graphrag/graphrag/cli/main.py) |
| Public Python API | [packages/graphrag/graphrag/api/__init__.py](packages/graphrag/graphrag/api/__init__.py) |
| Add / modify indexing workflow | [packages/graphrag/graphrag/index/workflows/factory.py](packages/graphrag/graphrag/index/workflows/factory.py) + [packages/graphrag/graphrag/index/workflows/__init__.py](packages/graphrag/graphrag/index/workflows/__init__.py) (registry dict) |
| Pipeline runner | [packages/graphrag/graphrag/index/run/run_pipeline.py](packages/graphrag/graphrag/index/run/run_pipeline.py) |
| Workflow context type | [packages/graphrag/graphrag/index/typing/context.py](packages/graphrag/graphrag/index/typing/context.py) |
| Root config schema | [packages/graphrag/graphrag/config/models/graph_rag_config.py](packages/graphrag/graphrag/config/models/graph_rag_config.py) |
| Config loading | [packages/graphrag/graphrag/config/load_config.py](packages/graphrag/graphrag/config/load_config.py) |
| Config defaults | [packages/graphrag/graphrag/config/defaults.py](packages/graphrag/graphrag/config/defaults.py) |
| Query engines | [packages/graphrag/graphrag/query/factory.py](packages/graphrag/graphrag/query/factory.py) + [packages/graphrag/graphrag/query/structured_search/](packages/graphrag/graphrag/query/structured_search/) |
| Data model classes | [packages/graphrag/graphrag/data_model/](packages/graphrag/graphrag/data_model/) |
| Prompt templates | [packages/graphrag/graphrag/prompts/](packages/graphrag/graphrag/prompts/) (`index/` + `query/`) |
| Graph algorithms (Leiden, modularity, LCC) | [packages/graphrag/graphrag/graphs/](packages/graphrag/graphrag/graphs/) |
| Add storage backend | `packages/graphrag-storage/` — register via `register_storage(type, factory)` |
| Add vector store | `packages/graphrag-vectors/` — register via `register_vector_store()` |
| Task definitions | [pyproject.toml](pyproject.toml) under `[tool.poe.tasks]` |

Built-in pipelines registered in `PipelineFactory`: `Standard`, `Fast`, `StandardUpdate`, `FastUpdate`. Standard uses full LLM extraction; Fast substitutes `extract_graph_nlp` (spaCy) + `prune_graph`.

## Architectural conventions

1. **Factory + registry everywhere.** Every pluggable subsystem exposes `create_X(config)` and `register_X(type, factory)`. Add new backends by registering, not by branching in core. Workflows are registered via the dict in `index/workflows/__init__.py`, not via decorators.
2. **Async everywhere.** All workflows, storage ops, LLM calls, and table I/O are `async`. `nest_asyncio2` is applied as an import side-effect in `graphrag-llm/__init__.py` — be aware it patches the running loop.
3. **Streaming row-by-row table I/O.** Data flows through `TableProvider` (async-iterable rows), not whole DataFrames. Tables expose `open()`, `write_dataframe()`, `length()`, async iteration. Preserve streaming — don't materialize into giant lists.
4. **Workflow contract.**
   ```python
   async def run_workflow(config: GraphRagConfig, context: PipelineRunContext) -> WorkflowFunctionOutput:
       ...
       return WorkflowFunctionOutput(result=..., stop_flag=False)
   ```
   Workflows catch their own exceptions, route to `context.callbacks` error handlers, and return an empty result rather than crashing the pipeline. Shared state goes through `context.state` (persisted to `context.json`).
5. **Config cascade.** CLI overrides → `settings.[yaml|yml|json]` in `root_dir` → env vars → Pydantic `Field` defaults in `config/models/*`. Don't hardcode — add a field with default + description.
6. **Error handling philosophy.** Use `ErrorHandlerFn` callbacks rather than raising in workflows. Only raise at boundaries (CLI, public API).
7. **Callback system.** `WorkflowCallbacks` exposes lifecycle hooks. Wire new callbacks in rather than printing directly.

When in doubt, find an existing example of the same kind of change and mirror its structure.

## Dev workflow

Toolchain: `uv` + `poethepoet` (`poe`) + `ruff` + `pyright` + `pytest` + `semversioner` + `hatchling`. **No pre-commit hooks** — checks are manual.

**Quality gate (run before claiming work is done):**
```bash
uv run poe check        # format-check + ruff + pyright
uv run poe fix          # auto-fix safe issues
uv run poe format       # ruff format + import sort
```

**Tests:**
```bash
uv run poe test                  # all + coverage
uv run poe test_unit
uv run poe test_integration      # hits external services (needs .env)
uv run poe test_smoke            # end-to-end pipeline runs
uv run poe test_only <pattern>
```
Pytest config: `asyncio_mode = "auto"` (no `@pytest.mark.asyncio` needed), 1000s timeout, `.env` auto-loaded.

**Changelog (required for user-visible changes):**
```bash
uv run semversioner add-change -t <patch|minor|major> -d "<description>"
```
Drops a JSON file in `.semversioner/next-release/`. CI enforces this on PRs.

**Build / release:** `uv run poe build` / `uv run poe release`. See [RELEASE.md](RELEASE.md).

See [DEVELOPING.md](DEVELOPING.md) for `uv sync`, Azurite setup, and llvm/python-dev troubleshooting.

## Things to avoid

- Hardcoding backend choices instead of going through factories
- Materializing whole tables when streaming would do
- Raising from inside workflows (use the error-handler callback)
- Adding pre-commit / `--no-verify` shortcuts; the project relies on `poe check` and CI
- Writing `from packages.graphrag...` — always import from `graphrag`/`graphrag_*`
- Skipping the semversioner entry on user-visible changes
