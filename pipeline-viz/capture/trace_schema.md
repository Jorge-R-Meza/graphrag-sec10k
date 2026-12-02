# pipeline_trace/ sidecar schema

Written by `run_capture.py` (+ `query_capture.py`) into `<index_dir>/pipeline_trace/`.
Plain JSONL/parquet keyed by **stable ids** — chunk sha512 (`text_units.id`),
entity **title**, integer **community** — never the uuid ids, which finalize
regenerates. The Streamlit app reads only these files + the index parquets;
it never imports graphrag.

## manifest.json

```json
{
  "captured_at": "...", "index_dir": "...", "workflows": ["create_community_reports", "extract_graph"],
  "config_file": ".../my-project/settings.validation.yaml",   // the settings file replayed
  "git_sha": "<replaying tree>", "build_git_sha": "<from output/build_manifest.json>",
  "knobs": {"two_phase": true, "phase1_entities_only": true, "...": "as loaded from the settings file"},
  "completion_calls_attempted": 0,     // MUST be 0 — tripwire makes >0 impossible without abort
  "records": {"extraction": N, "summarize": N, "reports": N},
  "coverage": {"expected": N, "explained": N, "unexplained_sample": [...]},
  "offsets": {"derived": N, "matched": N, "index_chunks": N},
  "error": null
}
```

`coverage`: every (entity title, chunk) provenance pair in the real
`entities.parquet` should be explained by a captured extraction record;
renames (self-reference / filer aliasing) legitimately reduce it.

## extraction.jsonl — one record per parser invocation

```json
{"chunk_id": "<sha512 | __orphan_classifier__>",
 "phase": "phase1_entities | phase2_combined | inline_classify | orphan_classify",
 "pass_index": 0,
 "raw_llm_response": "<concatenated response incl. gleanings>",
 "raw_record_count": 12,
 "parsed_entities": [{"title": "...", "type": "...", "description": "..."}],
 "parsed_relationships": [{"source": "...", "target": "...", "description": "...", "weight": 1.0}],
 "parse_status": "clean | dropped", "dropped_records": 0}
```

Plus derived skip markers: `{"chunk_id", "phase": "phase2_combined",
"pass_index": p, "skipped": true}` — the chunk's entity reference was
unchanged in pass p, so no LLM call was made (extract_graph.py skip logic).

## summarize.jsonl — one record per merge LLM call

```json
{"kind": "entity | edge", "id": "<title | SRC__TGT>",
 "inputs": {"fragments": [{"label": "...", "text": "...", "n_text_units": 2}],
            "relationship_context": "..."},           // scoped path
 // or     {"descriptions": ["...", "..."]},           // non-scoped path
 "raw_llm_response": "...",
 "parsed_description": "...",
 "parsed_claims": [{"scope": "...", "statement": "...", "...": "ScopedClaim fields"}]}
```

Token-budget rollups produce multiple records per id (a sequence, in order).

## reports.jsonl — one record per community report generation

```json
{"community": 42, "level": 1,
 "input_context": "<the exact entity/relationship table string sent to the LLM>",
 "title": "...", "rating": 7.5, "summary": "...",
 "text_output": "<full report text>", "structured_output_json": "..."}
```

## chunks.parquet — exact char offsets (deterministic re-chunk)

`chunk_id, document_id, n_tokens, char_start, char_end, matched` — token
windows replayed via split_text_on_tokens; `matched` = sha512(chunk text)
equals a real `text_units.id`. The stock create_chunk_results offsets are
cumulative and wrong under token overlap; these are exact.

## query_traces.jsonl — one record per recorded query (append-only)

```json
{"query": "...", "method": "local | basic | global", "created": "...",
 "seeds": [{"title": "...", "score": 0.83, "rank": 0}],   // basic: chunk ids
 "entity_titles": ["..."],                                  // local context entities
 "text_unit_ids": ["<sha512>"],                             // context chunks (mapped from short ids)
 "reports": [{"community": 42, "title": "..."}],
 "provenance_note": "global search ... reports only."       // present where a gap exists
}
```

Cost model: global = zero API calls; local/basic = exactly one embedding call
(the query); completions are tripwired in every mode. Drift is unsupported —
its HyDE primer requires a completion.
