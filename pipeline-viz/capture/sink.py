"""Thread-safe collectors for captured intermediates + sidecar writers."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

ORPHAN_ID = "__orphan_classifier__"


def _jsonable(v: Any) -> Any:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {k: _jsonable(x) for k, x in dataclasses.asdict(v).items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


class TraceSink:
    """Accumulates extraction / summarize / report records during replay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.extraction: list[dict] = []
        self.summarize: list[dict] = []
        self.reports: list[dict] = []
        self._pass_counter: dict[tuple[str, str], int] = defaultdict(int)

    # ------------------------------------------------------------------ #
    def extraction_record(
        self,
        source_id: str,
        phase: str,
        raw_response: str,
        entities_df,
        relationships_df,
        raw_record_count: int,
    ) -> None:
        chunk_id = source_id or ORPHAN_ID
        with self._lock:
            pass_index = self._pass_counter[chunk_id, phase]
            self._pass_counter[chunk_id, phase] += 1
            parsed_e = entities_df.to_dict("records") if len(entities_df) else []
            parsed_r = (
                relationships_df.to_dict("records") if len(relationships_df) else []
            )
            parsed_total = len(parsed_e) + len(parsed_r)
            status = "clean" if parsed_total >= raw_record_count else "dropped"
            self.extraction.append({
                "chunk_id": chunk_id,
                "phase": phase,
                "pass_index": pass_index,
                "raw_llm_response": raw_response,
                "raw_record_count": raw_record_count,
                "parsed_entities": _jsonable(parsed_e),
                "parsed_relationships": _jsonable(parsed_r),
                "parse_status": status,
                "dropped_records": max(0, raw_record_count - parsed_total),
            })

    def summarize_record(
        self,
        kind: str,
        id_: Any,
        inputs: dict,
        raw_response: str,
        description: str,
        claims: list,
    ) -> None:
        key = id_ if isinstance(id_, str) else "__".join(map(str, id_))
        with self._lock:
            self.summarize.append({
                "kind": kind,
                "id": key,
                "inputs": _jsonable(inputs),
                "raw_llm_response": raw_response,
                "parsed_description": description,
                "parsed_claims": _jsonable(claims),
            })

    def report_record(self, community, level: int, input_context: str, report) -> None:
        rec = {
            "community": int(community)
            if str(community).lstrip("-").isdigit()
            else community,
            "level": int(level),
            "input_context": input_context,
        }
        if report is not None:
            # CommunityReport is a TypedDict (summarize_communities/typing.py);
            # tolerate an attribute-style object too.
            get = (
                report.get
                if isinstance(report, dict)
                else lambda k, d=None: getattr(report, k, d)
            )
            rec.update({
                "title": get("title"),
                "rating": get("rank"),
                "text_output": get("full_content"),
                "structured_output_json": get("full_content_json"),
                "summary": get("summary"),
            })
        else:
            rec["title"] = None
        with self._lock:
            self.reports.append(rec)

    # ------------------------------------------------------------------ #
    def derive_phase2_skips(self) -> list[dict]:
        """A chunk present in pass p-1 but absent in pass p (which ran for
        others) was skipped: its entity reference was unchanged, no LLM call."""
        by_pass: dict[int, set[str]] = defaultdict(set)
        for r in self.extraction:
            if r["phase"] == "phase2_combined":
                by_pass[r["pass_index"]].add(r["chunk_id"])
        markers = []
        for p in sorted(by_pass):
            if p == 0:
                continue
            markers.extend(
                {
                    "chunk_id": chunk,
                    "phase": "phase2_combined",
                    "pass_index": p,
                    "skipped": True,
                }
                for chunk in by_pass[p - 1] - by_pass[p]
            )
        return markers

    def write(self, trace_dir: Path) -> dict[str, int]:
        trace_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for name, rows in (
            ("extraction", self.extraction + self.derive_phase2_skips()),
            ("summarize", self.summarize),
            ("reports", self.reports),
        ):
            if not rows:
                counts[name] = 0
                continue
            with (trace_dir / f"{name}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[name] = len(rows)
        return counts
