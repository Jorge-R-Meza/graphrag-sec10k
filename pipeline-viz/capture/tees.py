"""Class/module-level capture patches over the graphrag pipeline.

Seams (verified against the working tree, 2026-09-04):

* GraphExtractor._process_result (graph_extractor.py:204) — where the raw
  concatenated LLM response, the chunk id (source_id) and both parsed
  DataFrames coexist for the phase-1 entity extractor and the phase-2
  relationship extractor (GraphExtractor.__call__ routes through it).
* Phase tag: construction order among GraphExtractor instances —
  strategies/two_phase.py builds entity_extractor (:155) before
  relationship_extractor (:245); a single-phase build makes exactly one
  (extract_graph.py:176). Instances with prompt=="" (none today) are tagged
  "classifier" defensively.
* The endpoint classifiers no longer go through an extractor: they call
  parser.parse_extraction_results directly, bound BY NAME in their modules
  (strategies/inline_classify.py:90 with the real chunk id,
  strategies/orphan_classify.py:136 with source_id ""), so the tee patches
  each module's attribute — patching parser.py itself would miss them.
* ScopedSummarizeExtractor._summarize_call (scoped_summary_extractor.py:383)
  + parse_scoped_output — a contextvar set in the former lets a tee on the
  latter attach the raw LLM output to the entity/edge id (the raw string is
  otherwise a local). Same-stack set/read: safe under tasks AND threads.
* SummarizeExtractor._summarize_descriptions_with_llm
  (description_summary_extractor.py:149) — returns the raw content directly.
* summarize_communities.run_extractor (summarize_communities.py:136) —
  community id, level, exact input context and the parsed report in one
  frame; referenced by global name inside its own module, so a module-attr
  patch intercepts every call.
"""

from __future__ import annotations

import contextvars
import itertools
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .sink import TraceSink

_seq = itertools.count()
_seq_lock = threading.Lock()
_current_summarize: contextvars.ContextVar[tuple[Any, Any] | None] = (
    contextvars.ContextVar("viz_current_summarize", default=None)
)

_installed: list[tuple[object, str, object]] = []


def _patch(obj: object, name: str, repl) -> None:
    _installed.append((obj, name, getattr(obj, name)))
    setattr(obj, name, repl)


def uninstall_all() -> None:
    for obj, name, orig in reversed(_installed):
        setattr(obj, name, orig)
    _installed.clear()


# --------------------------------------------------------------------------- #
def _count_raw_records(result, tuple_delimiter, record_delimiter) -> int:
    from graphrag.index.operations.extract_graph.parser import (
        RECORD_DELIMITER,
        TUPLE_DELIMITER,
    )

    return sum(
        1
        for seg in str(result).split(record_delimiter or RECORD_DELIMITER)
        if (tuple_delimiter or TUPLE_DELIMITER) in seg
    )


def install_extraction_tee(sink: TraceSink) -> None:
    global _seq
    from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
    from graphrag.index.operations.extract_graph.strategies import (
        inline_classify as ic_mod,
    )
    from graphrag.index.operations.extract_graph.strategies import (
        orphan_classify as oc_mod,
    )

    _seq = itertools.count()  # phase tagging restarts with every install
    orig_init = GraphExtractor.__init__
    orig_process = GraphExtractor._process_result

    def init_tee(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        prompt = getattr(self, "_extraction_prompt", "") or ""
        if prompt == "":
            self._viz_phase = "classifier"
        else:
            with _seq_lock:
                n = next(_seq)
            self._viz_phase = "phase1_entities" if n == 0 else "phase2_combined"

    def process_tee(
        self, result, source_id, tuple_delimiter, record_delimiter, entity_types=None
    ):
        ents, rels = orig_process(
            self,
            result,
            source_id,
            tuple_delimiter,
            record_delimiter,
            entity_types=entity_types,
        )
        phase = getattr(self, "_viz_phase", "unknown")
        if phase == "classifier":
            phase = "inline_classify" if source_id else "orphan_classify"
        sink.extraction_record(
            source_id,
            phase,
            str(result),
            ents,
            rels,
            _count_raw_records(result, tuple_delimiter, record_delimiter),
        )
        return ents, rels

    _patch(GraphExtractor, "__init__", init_tee)
    _patch(GraphExtractor, "_process_result", process_tee)

    # Endpoint classifiers: module-bound parser calls, fixed phase per module.
    def _classifier_tee(mod, phase: str) -> None:
        orig = mod.parse_extraction_results

        def parse_tee(*args, **kwargs):
            ents, rels = orig(*args, **kwargs)
            a = list(args)
            result = kwargs.get("result", a[0] if a else "")
            source_id = kwargs.get("source_id", a[1] if len(a) > 1 else "")
            td = kwargs.get("tuple_delimiter", a[2] if len(a) > 2 else None)
            rd = kwargs.get("record_delimiter", a[3] if len(a) > 3 else None)
            sink.extraction_record(
                source_id,
                phase,
                str(result),
                ents,
                rels,
                _count_raw_records(result, td, rd),
            )
            return ents, rels

        _patch(mod, "parse_extraction_results", parse_tee)

    _classifier_tee(ic_mod, "inline_classify")
    _classifier_tee(oc_mod, "orphan_classify")


# --------------------------------------------------------------------------- #
def install_summarize_tee(sink: TraceSink) -> None:
    from graphrag.index.operations.summarize_descriptions import (
        scoped_summary_extractor as ss_mod,
    )
    from graphrag.index.operations.summarize_descriptions.description_summary_extractor import (
        SummarizeExtractor,
    )
    from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
        ScopedSummarizeExtractor,
    )

    # -- scoped path (this project's default) -------------------------------
    orig_call = ScopedSummarizeExtractor._summarize_call
    orig_parse = ss_mod.parse_scoped_output

    async def summarize_call_tee(self, id, fragments, context_block, collect_claims):
        token = _current_summarize.set((id, {"raw": ""}))
        try:
            result = await orig_call(self, id, fragments, context_block, collect_claims)
        finally:
            state = _current_summarize.get()
            _current_summarize.reset(token)
        raw = state[1]["raw"] if state else ""
        kind = "entity" if isinstance(id, str) else "edge"
        sink.summarize_record(
            kind=kind,
            id_=id,
            inputs={
                "fragments": [
                    {
                        "label": f.label,
                        "text": f.text,
                        "n_text_units": len(f.text_unit_ids),
                    }
                    for f in fragments
                ],
                "relationship_context": context_block,
            },
            raw_response=raw,
            description=result.description,
            claims=result.claims,
        )
        return result

    def parse_tee(output, *args, **kwargs):
        state = _current_summarize.get()
        if state is not None:
            state[1]["raw"] = str(output)
        return orig_parse(output, *args, **kwargs)

    _patch(ScopedSummarizeExtractor, "_summarize_call", summarize_call_tee)
    _patch(ss_mod, "parse_scoped_output", parse_tee)

    # -- non-scoped path ----------------------------------------------------
    orig_llm = SummarizeExtractor._summarize_descriptions_with_llm

    async def llm_tee(self, id, descriptions):
        content = await orig_llm(self, id, descriptions)
        kind = "entity" if isinstance(id, str) else "edge"
        sink.summarize_record(
            kind=kind,
            id_=id,
            inputs={"descriptions": list(descriptions)},
            raw_response=str(content),
            description=str(content),
            claims=[],
        )
        return content

    _patch(SummarizeExtractor, "_summarize_descriptions_with_llm", llm_tee)


# --------------------------------------------------------------------------- #
def install_reports_tee(sink: TraceSink) -> None:
    from graphrag.index.operations.summarize_communities import (
        summarize_communities as sc_mod,
    )

    orig = sc_mod.run_extractor

    async def run_extractor_tee(
        community, input, level, model, extraction_prompt, max_report_length
    ):
        report = await orig(
            community, input, level, model, extraction_prompt, max_report_length
        )
        sink.report_record(community, level, input, report)
        return report

    _patch(sc_mod, "run_extractor", run_extractor_tee)
