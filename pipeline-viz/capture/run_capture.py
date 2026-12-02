"""One-shot instrumented cache-replay of the my-project index -> pipeline_trace/.

Replays create_community_reports + extract_graph (in that order: reports must
read the PRISTINE final parquets for byte-identical contexts, because the
extraction replay overwrites entities/relationships with pre-finalize
intermediates) inside a DISPOSABLE COPY of the index dir, with:

  * an egress tripwire — any cache miss raises instead of spending (zero
    completion calls, guaranteed, not observed);
  * capture tees on the extractor / classifiers / summarizers / report
    extractor;
  * a deterministic re-chunk for exact char offsets.

The real index dir is touched only to write <index>/pipeline_trace/.

The recipe is declarative: everything the build used comes from the settings
file, EXCEPT chunk limits — build_index.py's --limit-chunks flags are
CLI-only, so they are restored from the index's own build_manifest.json
(which records what the index was actually built with). That makes a capture
of a chunk-limited build (--index my-project/output_sample) replay exactly
the sampled chunks, fully from cache.
Pickle checkpoints are disabled for the replay: a stale checkpoint would
restore a chunk without calling the extractor, and the tee would miss it.

Run from the repo root (the graphrag venv — NOT the app's .venv):

    uv run --no-sync python pipeline-viz/capture/run_capture.py
    uv run --no-sync python pipeline-viz/capture/run_capture.py \\
        --config settings.yaml --stages reports --keep-workspace

Config choice: settings.validation.yaml is preferred when present, else
settings.yaml; it must carry the model block the cache was written with. A
wrong choice is safe: every call misses and the tripwire aborts with zero
spend. Only the non-secret entries of my-project/.env are loaded (model name
and endpoint); placeholder credentials are forced into the process.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CAPTURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAPTURE_DIR.parent))  # pipeline-viz root: capture.* imports

from capture import offsets as offsets_mod  # noqa: E402
from capture import tees  # noqa: E402
from capture.project import (  # noqa: E402
    DEFAULT_PROJECT_ROOT,
    REPO_ROOT,
    apply_manifest_chunk_limits,
    load_project_config,
    redirect_storage,
    resolve_config_file,
    resolve_index_dir,
    resolve_project_root,
)
from capture.sink import TraceSink  # noqa: E402
from capture.zero_spend import CacheMissError, Tripwire, disable_retries  # noqa: E402

COPY_FILES = ("context.json",)  # pipeline state, in case a workflow is stateful


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--index", default=None, help="built index dir (default: <project-root>/output)"
    )
    p.add_argument(
        "--project-root",
        default=None,
        help=f"workspace holding settings.yaml (default: {DEFAULT_PROJECT_ROOT})",
    )
    p.add_argument(
        "--config",
        default=None,
        help="settings file name relative to the project root "
        "(default: settings.validation.yaml if present, else settings.yaml)",
    )
    p.add_argument(
        "--stages",
        default="reports,extraction",
        help="comma list of reports,extraction (order fixed internally)",
    )
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--keep-workspace", action="store_true")
    return p.parse_args()


def cache_source(config, project_root: Path) -> Path | None:
    """The workspace's LLM cache as the settings file declares it (relative
    paths resolve against the project root, exactly as in a build)."""
    storage = config.cache.storage
    if storage is None or not getattr(storage, "base_dir", None):
        return None
    base = Path(storage.base_dir)
    return base if base.is_absolute() else project_root / base


def build_workspace(index_dir: Path, cache_dir: Path | None) -> Path:
    """Disposable copy: the index's parquets + pipeline state + the LLM cache
    (read-only on a full-hit replay; copied so the real one is never touched)."""
    ws = Path(tempfile.mkdtemp(prefix=f"vizcap_{index_dir.name}_"))
    for f in index_dir.glob("*.parquet"):
        shutil.copy2(f, ws / f.name)
    for f in COPY_FILES:
        src = index_dir / f
        if src.exists():
            shutil.copy2(src, ws / f)
    if cache_dir is not None and cache_dir.is_dir():
        shutil.copytree(cache_dir, ws / "cache")
    (ws / "logs").mkdir(exist_ok=True)
    return ws


def configure(args, config, workspace: Path):
    redirect_storage(config, workspace)
    # Stale pickles (system temp, keyed by corpus + config fingerprint) would
    # restore chunks/reports without an LLM call — invisible to the tees.
    config.checkpoints.enabled = False

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    workflows = []
    if "reports" in stages:
        workflows.append("create_community_reports")  # FIRST: pristine finals
    if "extraction" in stages:
        workflows.append("extract_graph")
    if not workflows:
        sys.exit("error: --stages must name reports and/or extraction")
    config.workflows = workflows
    return config


async def replay(config) -> list:
    from graphrag import api
    from graphrag.callbacks.console_workflow_callbacks import ConsoleWorkflowCallbacks
    from graphrag.config.enums import IndexingMethod

    return await api.build_index(
        config=config,
        method=IndexingMethod.Standard,  # ignored: config.workflows takes precedence
        is_update_run=False,
        callbacks=[ConsoleWorkflowCallbacks(verbose=False)],
        verbose=False,
    )


def coverage_check(index_dir: Path, sink: TraceSink) -> dict:
    """Every (entity title, chunk) provenance pair in the REAL index should be
    explained by a captured extraction record. Renames (self-reference/filer
    aliasing) legitimately reduce this — reported, never hidden."""
    import pandas as pd

    ents = pd.read_parquet(index_dir / "entities.parquet")
    by_chunk: dict[str, set[str]] = {}
    for r in sink.extraction:
        titles = {str(e.get("title", "")).strip().upper() for e in r["parsed_entities"]}
        by_chunk.setdefault(r["chunk_id"], set()).update(titles)

    def _as_list(v):
        if v is None or isinstance(v, float):
            return []
        try:
            return list(v)  # parquet list columns arrive as np.ndarray
        except TypeError:
            return []

    expected = explained = 0
    unexplained_sample = []
    for _, e in ents.iterrows():
        title = str(e["title"]).strip().upper()
        for tuid in _as_list(e.get("text_unit_ids")):
            expected += 1
            if title in by_chunk.get(tuid, set()):
                explained += 1
            elif len(unexplained_sample) < 10:
                unexplained_sample.append({"title": e["title"], "chunk": tuid[:16]})
    return {
        "expected": expected,
        "explained": explained,
        "unexplained_sample": unexplained_sample,
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _build_manifest_sha(index_dir: Path) -> str | None:
    """git sha the index was BUILT at (scripts/build_index.py writes it) — a
    replay against drifted code is the first thing to suspect on a miss."""
    mp = index_dir / "build_manifest.json"
    if not mp.exists():
        return None
    try:
        return json.loads(mp.read_text()).get("git_sha")
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    args = parse_args()
    project_root = resolve_project_root(args.project_root)
    config_file = resolve_config_file(project_root, args.config)
    index_dir = resolve_index_dir(project_root, args.index)

    t0 = time.time()
    config = load_project_config(config_file, concurrency=args.concurrency)
    chunk_limits = apply_manifest_chunk_limits(config, index_dir)
    if chunk_limits:
        print(f"chunk limits restored from build_manifest.json: {chunk_limits}")
    cache_dir = cache_source(config, project_root)
    workspace = build_workspace(index_dir, cache_dir)
    print(f"workspace copy: {workspace}")
    print(
        f"config: {config_file.name} (project root {project_root}); cache: {cache_dir}"
    )
    config = configure(args, config, workspace)
    n_models = disable_retries(config)
    if n_models == 0:
        sys.exit(
            "error: retry-disable found no model configs — config layout "
            "changed; refusing to run with retry-wrapped tripwire"
        )
    print(
        f"replaying workflows {config.workflows} (concurrency {args.concurrency}) "
        f"— tripwire armed, retries disabled on {n_models} model config(s), "
        f"checkpoints off"
    )

    sink = TraceSink()
    tw = Tripwire().install()
    tees.install_extraction_tee(sink)
    tees.install_summarize_tee(sink)
    tees.install_reports_tee(sink)

    error = None
    try:
        outputs = asyncio.run(replay(config))
        errored = [o for o in outputs if o.error is not None]
        for o in errored:
            print(f"  workflow error: {o.workflow}: {o.error}", file=sys.stderr)
        if errored:
            error = f"{len(errored)} workflow(s) errored"
    except CacheMissError as e:
        error = f"tripwire: {e}"
    finally:
        tees.uninstall_all()
        tw.uninstall()

    # sidecar FIRST — captured records must never be lost to a later failure
    trace_dir = index_dir / "pipeline_trace"
    counts = sink.write(trace_dir)

    # offsets derived from the REAL index dir (read-only); never fatal
    try:
        offsets_df, offsets_stats = offsets_mod.derive_offsets(config, index_dir)
        if len(offsets_df):
            offsets_df.to_parquet(trace_dir / "chunks.parquet", index=False)
    except Exception as e:
        offsets_stats = {"error": str(e)}
    cov = coverage_check(index_dir, sink) if sink.extraction else {}

    # stage runs may happen separately — merge counts from a prior manifest,
    # don't clobber
    prev_records = {}
    mp = trace_dir / "manifest.json"
    if mp.exists():
        try:
            prev_records = json.loads(mp.read_text()).get("records", {})
        except (OSError, json.JSONDecodeError):
            prev_records = {}
    counts = {**prev_records, **{k: v for k, v in counts.items() if v}}

    notes = []
    if tw.attempts and sink.reports and not any(r.get("title") for r in sink.reports):
        notes.append(
            "report cache predates the current report prompt (e.g. an uncached "
            "prompt-hardening rebuild): input contexts captured; raw outputs "
            "live in community_reports.parquet (full_content_json)."
        )
    phases = {r.get("phase") for r in sink.extraction}
    if tw.attempts and "phase1_entities" in phases and "phase2_combined" not in phases:
        notes.append(
            "phase-2 cache keys unreachable: the corpus entity list embedded in "
            "phase-2 prompts is derived from phase-1 PARSING, so parser changes "
            "since the build invalidate every phase-2 key. Phase-1 traces are "
            "complete; per-chunk final edges remain in relationships.parquet."
        )
    built_sha, now_sha = _build_manifest_sha(index_dir), _git_sha()
    if tw.attempts and built_sha and built_sha != now_sha:
        notes.append(
            f"code drift: index built at {built_sha[:10]}, replayed at "
            f"{now_sha[:10]} — a prompt/parser change between them is the "
            "usual cause of a miss."
        )
    manifest = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "index_dir": str(index_dir),
        "config_file": str(config_file),
        "git_sha": now_sha,
        "build_git_sha": built_sha,
        "workspace": str(workspace),
        "workflows": list(config.workflows),
        "chunk_limits": chunk_limits,
        "knobs": {
            "two_phase": config.extract_graph.two_phase,
            "phase1_entities_only": config.extract_graph.phase1_entities_only,
            "inline_classify": config.extract_graph.inline_endpoint_classification,
            "extraction_variant": config.extract_graph.variant,
            "relationship_passes": config.extract_graph.relationship_passes,
            "pass_entity_list": config.extract_graph.pass_entity_list,
            "stateless_gleanings": config.extract_graph.stateless_gleanings,
            "scoped_facts": config.scoped_facts.enabled,
            "derive_scope": config.scoped_facts.derive_scope,
            "doc_scoped": config.document_scoped_communities.enabled,
        },
        "completion_calls_attempted": tw.attempts,
        "records": counts,
        "coverage": cov,
        "offsets": offsets_stats,
        "duration_s": round(time.time() - t0, 1),
        "error": error,
        "notes": notes,
    }
    (trace_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "completion_calls_attempted",
                    "records",
                    "coverage",
                    "offsets",
                    "duration_s",
                    "error",
                )
            },
            indent=2,
        )
    )
    if not args.keep_workspace:
        shutil.rmtree(workspace, ignore_errors=True)
        print("workspace removed")
    else:
        print(f"workspace kept: {workspace}")
    if error:
        sys.exit(2)
    print(f"\nsidecar written: {trace_dir}")


if __name__ == "__main__":
    main()
