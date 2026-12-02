"""Anti-overfit hillclimbing harness for query/hop/v4.py.

Splits evaluation into:
  - dev     (PQ1-PQ10): used for diagnosing general harness weaknesses
  - holdout (HQ1-HQ6):  source-verified unseen questions used ONLY as the
                        generalization / non-regression gate

Every candidate iteration runs N repeats (default 2) on BOTH splits against the
configured endpoint, scores every answer with a deterministic slot+trap rubric
(zero LLM-judge drift), logs full traces under output/query_runs/, and applies
a strict keep/revert gate before recording the iteration in
logs/hillclimb/history.json and logs/hillclimb/history.md.

Usage (from my-project/):
    uv run --no-sync python experiments/hillclimb_hop.py --tag baseline --repeats 2
    uv run --no-sync python experiments/hillclimb_hop.py --tag iter1 --note "..." --repeats 2
    uv run --no-sync python experiments/hillclimb_hop.py --score-existing <run_dir> --split dev
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUITES_PATH = Path(__file__).resolve().parent / "hillclimb_suites.json"
LEDGER_DIR = PROJECT_ROOT / "logs" / "hillclimb"
HISTORY_JSON = LEDGER_DIR / "history.json"
HISTORY_MD = LEDGER_DIR / "history.md"


def load_suites() -> dict[str, list[dict[str, Any]]]:
    return json.loads(SUITES_PATH.read_text(encoding="utf-8"))


def score_answer(answer: str | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic slot + trap scorer in [0.0, 1.0]."""
    text = (answer or "").strip()
    if not text:
        return {
            "score": 0.0,
            "hit_slots": [],
            "missed_slots": [s["name"] for s in spec["slots"]],
            "traps": [],
            "empty": True,
        }

    hit_slots: list[str] = []
    missed_slots: list[str] = []
    raw = 0.0
    total_w = sum(float(s["weight"]) for s in spec["slots"]) or 1.0
    for slot in spec["slots"]:
        ok = all(re.search(pat, text, re.I | re.S) for pat in slot["all_of"])
        if ok:
            hit_slots.append(slot["name"])
            raw += float(slot["weight"])
        else:
            missed_slots.append(slot["name"])

    score = raw / total_w
    triggered_traps: list[str] = []
    for trap in spec.get("traps", []):
        if re.search(trap["pattern"], text, re.I | re.S):
            triggered_traps.append(trap["name"])
            score -= float(trap["penalty"])

    score = round(max(0.0, min(1.0, score)), 4)
    return {
        "score": score,
        "hit_slots": hit_slots,
        "missed_slots": missed_slots,
        "traps": triggered_traps,
        "empty": False,
    }


def evaluate_gate(
    dev_mean: float,
    holdout_mean: float,
    best: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Anti-overfit keep/revert rule."""
    if best is None:
        return True, "BASELINE"
    b_dev = float(best["dev_mean"])
    b_hold = float(best["holdout_mean"])
    d_dev = dev_mean - b_dev
    d_hold = holdout_mean - b_hold
    if d_dev >= 0.01 and d_hold >= -0.03:
        return True, f"KEEP (dev {d_dev:+.3f}, holdout {d_hold:+.3f})"
    if d_dev >= -0.01 and d_hold >= 0.02:
        return (
            True,
            f"KEEP (generalization gain: dev {d_dev:+.3f}, holdout {d_hold:+.3f})",
        )
    if d_dev >= 0.01 and d_hold < -0.03:
        return (
            False,
            f"REJECT (overfit: dev {d_dev:+.3f} but holdout regressed {d_hold:+.3f})",
        )
    return False, f"REJECT (no clear gain: dev {d_dev:+.3f}, holdout {d_hold:+.3f})"


def _run_unit_tests() -> tuple[bool, str]:
    proc = subprocess.run(
        ["uv", "run", "--no-sync", "pytest", "my-project/tests/query"],
        cwd=PROJECT_ROOT.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-3:]
    return proc.returncode == 0, " | ".join(tail)


def _warm_v4():
    """Load graph and bge-m3 once across repeats (identical to hop_ui.py)."""
    import graphrag_llm.embedding as emb_mod
    from query.hop import v4

    if not hasattr(emb_mod, "_hc_orig_create_embedding"):
        emb_mod._hc_orig_create_embedding = emb_mod.create_embedding  # noqa: SLF001
        emb_mod._hc_emb_cache = {}  # noqa: SLF001

        def _warm_create(model_config, **kwargs):
            key = (
                str(getattr(model_config, "type", "")),
                str(getattr(model_config, "model", "")),
            )
            cache = emb_mod._hc_emb_cache  # noqa: SLF001
            if key not in cache:
                cache[key] = emb_mod._hc_orig_create_embedding(model_config, **kwargs)  # noqa: SLF001
            return cache[key]

        emb_mod.create_embedding = _warm_create

    cached_graph = v4.load_graph()
    v4.load_graph = lambda: cached_graph
    return v4


async def run_split(
    v4,
    split_name: str,
    specs: list[dict[str, Any]],
    *,
    tag: str,
    repeats: int,
) -> dict[str, Any]:
    per_q: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in specs}
    run_dirs: list[str] = []

    for rep in range(1, repeats + 1):
        run = v4.start_run(
            f"hc-{tag}-{split_name}-r{rep}",
            {"hillclimb_tag": tag, "split": split_name, "repeat": rep},
        )
        run_dirs.append(str(run.path))
        print(
            f"\n--- [{tag}] {split_name.upper()} repeat {rep}/{repeats} ({run.path.name}) ---",
            flush=True,
        )
        for idx, spec in enumerate(specs, 1):
            qid = spec["id"]
            q = spec["question"]
            t0 = time.monotonic()
            error = None
            res: dict[str, Any] | None = None
            try:
                res = await v4.traverse(q)
            except Exception as ex:
                error = f"{type(ex).__name__}: {ex}"
            dt = round(time.monotonic() - t0, 1)
            v4.log_result(run, q, res, seconds=dt, number=idx, error=error)

            ans = (res or {}).get("answer") if not error else None
            graded = score_answer(ans, spec)
            steps = (res or {}).get("steps")
            calls = len(((res or {}).get("trace") or {}).get("calls") or [])
            finalized = any(
                c.get("phase") == "finalize"
                for c in (((res or {}).get("trace") or {}).get("calls") or [])
            )
            rec = {
                "repeat": rep,
                "score": graded["score"],
                "hit_slots": graded["hit_slots"],
                "missed_slots": graded["missed_slots"],
                "traps": graded["traps"],
                "empty": graded["empty"],
                "steps": steps,
                "calls": calls,
                "finalized": finalized,
                "seconds": dt,
                "error": error,
                "answer_preview": (ans or "")[:300],
            }
            per_q[qid].append(rec)
            print(
                f"  {qid} R{rep}: score={graded['score']:.2f} steps={steps} "
                f"fin={finalized} ({dt}s) missed={graded['missed_slots']} traps={graded['traps']}",
                flush=True,
            )

    q_means = {
        qid: round(statistics.mean(r["score"] for r in recs), 4)
        for qid, recs in per_q.items()
    }
    rep_means = [
        round(
            statistics.mean(per_q[s["id"]][rep - 1]["score"] for s in specs),
            4,
        )
        for rep in range(1, repeats + 1)
    ]
    all_steps = [
        r["steps"] for recs in per_q.values() for r in recs if r["steps"] is not None
    ]
    all_empty = sum(1 for recs in per_q.values() for r in recs if r["empty"])
    all_fin = sum(1 for recs in per_q.values() for r in recs if r["finalized"])

    return {
        "split": split_name,
        "repeats": repeats,
        "mean": round(statistics.mean(q_means.values()), 4),
        "repeat_means": rep_means,
        "avg_steps": round(statistics.mean(all_steps), 2) if all_steps else None,
        "empty_count": all_empty,
        "finalized_count": all_fin,
        "per_question_mean": q_means,
        "per_question_runs": per_q,
        "run_dirs": run_dirs,
    }


def _load_history() -> list[dict[str, Any]]:
    if not HISTORY_JSON.is_file():
        return []
    return json.loads(HISTORY_JSON.read_text(encoding="utf-8"))


def _best_accepted(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    accepted = [h for h in history if h.get("accepted")]
    return accepted[-1] if accepted else None


def _write_history(history: list[dict[str, Any]]) -> None:
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_JSON.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Hop v4 Hillclimb History",
        "",
        "| Iter | Tag | Decision | Dev Mean | Holdout Mean | Dev Steps | Holdout Steps | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, h in enumerate(history):
        lines.append(
            f"| {i} | `{h['tag']}` | {h['decision']} | "
            f"{h['dev_mean']:.3f} ({h['dev_repeat_means']}) | "
            f"{h['holdout_mean']:.3f} ({h['holdout_repeat_means']}) | "
            f"{h['dev_avg_steps']} | {h['holdout_avg_steps']} | {h.get('note', '')} |"
        )
    HISTORY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_existing_run(run_dir: Path, split: str) -> None:
    suites = load_suites()
    specs = suites[split]
    scores = []
    for i, spec in enumerate(specs, 1):
        qf = run_dir / f"q{i:03d}.json"
        if not qf.exists():
            continue
        data = json.loads(qf.read_text(encoding="utf-8"))
        g = score_answer(data.get("answer"), spec)
        scores.append(g["score"])
        print(
            f"{spec['id']} ({spec['topic']}): {g['score']:.2f} "
            f"missed={g['missed_slots']} traps={g['traps']}"
        )
    if scores:
        print(
            f"MEAN ({split}): {statistics.mean(scores):.4f} ({sum(scores):.2f}/{len(scores)})"
        )


async def main_async(args: argparse.Namespace) -> int:
    if args.score_existing:
        score_existing_run(Path(args.score_existing), args.split)
        return 0

    tests_ok, test_summary = _run_unit_tests()
    print(f"Unit tests: {'PASS' if tests_ok else 'FAIL'} — {test_summary}", flush=True)
    if not tests_ok:
        print("Aborting hillclimb evaluation because unit tests failed.", flush=True)
        return 1

    suites = load_suites()
    v4 = _warm_v4()

    t0 = time.monotonic()
    dev_res = await run_split(
        v4, "dev", suites["dev"], tag=args.tag, repeats=args.repeats
    )
    hold_res = await run_split(
        v4, "holdout", suites["holdout"], tag=args.tag, repeats=args.repeats
    )
    elapsed = round(time.monotonic() - t0, 1)

    history = _load_history()
    best = _best_accepted(history)
    accepted, decision = evaluate_gate(dev_res["mean"], hold_res["mean"], best)

    entry = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tag": args.tag,
        "note": args.note,
        "repeats": args.repeats,
        "elapsed_seconds": elapsed,
        "tests_ok": tests_ok,
        "dev_mean": dev_res["mean"],
        "dev_repeat_means": dev_res["repeat_means"],
        "dev_avg_steps": dev_res["avg_steps"],
        "holdout_mean": hold_res["mean"],
        "holdout_repeat_means": hold_res["repeat_means"],
        "holdout_avg_steps": hold_res["avg_steps"],
        "accepted": accepted,
        "decision": decision,
        "dev": dev_res,
        "holdout": hold_res,
    }
    history.append(entry)
    _write_history(history)

    print("\n" + "=" * 76)
    print(f"HILLCLIMB [{args.tag}] -> {decision}  ({elapsed}s)")
    print(
        f"  DEV     ({len(suites['dev'])}q x {args.repeats}): {dev_res['mean']:.4f}  repeats={dev_res['repeat_means']}  avg_steps={dev_res['avg_steps']}"
    )
    print(f"    per-q: {dev_res['per_question_mean']}")
    print(
        f"  HOLDOUT ({len(suites['holdout'])}q x {args.repeats}): {hold_res['mean']:.4f}  repeats={hold_res['repeat_means']}  avg_steps={hold_res['avg_steps']}"
    )
    print(f"    per-q: {hold_res['per_question_mean']}")
    print("=" * 76)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Anti-overfit hillclimber for hop v4")
    parser.add_argument(
        "--tag", default="eval", help="Iteration tag (e.g. baseline, iter1)"
    )
    parser.add_argument(
        "--note", default="", help="Short description of the change tested"
    )
    parser.add_argument(
        "--repeats", type=int, default=2, help="Repeats per question per split"
    )
    parser.add_argument(
        "--score-existing", default="", help="Score an existing query_runs dir"
    )
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
