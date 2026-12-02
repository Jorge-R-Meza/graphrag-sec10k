# my-project: the SEC 10-K workspace

This folder holds the GraphRAG workspace built over SEC 10-K filings of
semiconductor companies: the inputs, prompts and settings of the build, the
hop query engine, and the scripts and tests around them.

This file is the record of how the workspace got to its current shape: which
approaches were tried, what was measured, what was decided, and which files
were removed once they had served their purpose. The removed files are listed
at the end with what each one was for.

- Build recipe: [settings.yaml](settings.yaml) and [prompts/](prompts)
- Build entry point: [scripts/build_index.py](scripts/build_index.py)
- Query engine: [query/hop/v4.py](query/hop/v4.py), UI in [hop_ui.py](hop_ui.py)
- Current question suite: [query/corpus.json](query/corpus.json), gold answers
  in [experiments/sec10k_pred_gold.md](experiments/sec10k_pred_gold.md)
- Committed reference index: [experiments/sec10k_pred/](experiments/sec10k_pred)

## How to read the numbers

Almost every score below comes from a small question suite graded by hand
against source-verified gold answers, usually from a single run per question.
Two things limit what they show:

- **The endpoint is not deterministic at temperature 0.** The model is served
  with provider routing (`sort: throughput`, fallbacks allowed), so identical
  prompts can reach different backends. One question run three times at
  temperature 0 gave answer, stall, answer. In December 2026 the same question
  took 9, 8 and 10 steps along three different paths.
- **Single runs are noisy samples.** Individual questions flip between runs with
  no change to the index or the engine. Only large gaps are meaningful.

Where a result is a single run, a paired test or a replay, it says so.

## Corpus and indexes

| Index | Filings | Chunks | Entities | Relationships | Status |
| --- | --- | --- | --- | --- | --- |
| `sec10k_v1` | 12 (AAPL, ADI, AVGO, CRUS, MCHP, NXPI, ON, QCOM, QRVO, SWKS, SYNA, TXN), about 371k tokens | 342 | 6,900 | 16,115 | removed |
| `sec10k_pred` | 6 (AAPL, AVGO, CRUS, QCOM, QRVO, SWKS) | 173 | 3,444 | 5,015 | committed reference |

Filings are trimmed to Items 1, 1A, 3 and 7 and named `TICKER_10k_YYYY.txt`.
They were fetched from EDGAR with
[experiments/fetch_edgar_basket.py](experiments/fetch_edgar_basket.py).

`sec10k_v1` was the first index, built with two-phase extraction and untyped
relationship descriptions. `sec10k_pred` rebuilt the six-filer subset with one
change: the relationship prompt asks the model to begin every description with
a predicate label from a fixed list of 12. Everything from late July 2026 on
was measured on the six-filer corpus.

## Question suites

The suites changed as it became clear which questions separate a graph from
plain vector retrieval.

| Suite | Questions | What it tested | What was learned |
| --- | --- | --- | --- |
| v1 | Sweeps, cross-document aggregation and single-passage control questions over 12 filers | Completeness across filers, with controls a vector baseline should win | Sweeps with a lexical anchor (a company name) are easy for vector search at this corpus size |
| v2 | "Vector-hostile" questions | No anchor, near-duplicate year-attributed evidence, joins, proving absence | Useful for the structured-query experiment below |
| v4 | 8 cross-document questions | Evidence split across 2 to 5 filings with nothing lexical tying the pieces together | The suite that separated the methods (table below). Mined on 2026-07-20 by walking the index's edges, with every gold fact checked against the input text |
| pred | 8 questions (PQ1 to PQ8) over 6 filers | Multi-role intersections, cross-filer sweeps, chains without an anchor, disclosures that say "the Company" | The current suite. Designed on 2026-07-28 from the typed-edge index, no model involved in the design |

Only the pred suite is kept. Its gold file also holds two later questions (PQ9,
PQ10) that are not in the default set.

## Query engines

### Vector and stock GraphRAG search fall short on cross-document questions

On the v4 suite over `sec10k_v1`, strictly graded against the source text
(8 points available):

| Method | Score |
| --- | --- |
| Hop engine v2, best configuration | 5.50 |
| Global search | 3.80 |
| Original hop engine (v1) | 3.25 |
| Basic search (vector retrieval) | 3.06 |
| Structured-query layer | 0.33 |
| Local search | 0.00 |

Vector retrieval failed or fell short on 7 of the 8 questions. The clean
failures were the ones that need a cross-document join, an intersection or a
disambiguation: it never named Samsung on the multi-role question, never found
the wafer-fab joint venture, and on one question fabricated the join. It did
well only where the answer's names sit in the retrieved chunks. Local search
scored zero because its seed retrieval opened the wrong entities and it
refused to answer from an empty context.

**Decision:** build on the hop engine, where the model walks the graph one
action at a time and reads source chunks to verify figures.

### The hop engine was built in layers

The first engine (`hop_traversal`) gave the model six actions: SEARCH, VISIT,
EDGES, READ, TEXT and ANSWER. Its rule was to navigate on edges and verify on
chunks, because edge descriptions are lossy summaries. `hop_v2` added six
builds, each tested on its own:

1. **Rubric and seed.** One call up front writes the evidence slots a complete
   answer must fill and guesses candidate entities. The candidates are embedded
   against entity descriptions, so the walk starts at the right companies and
   not at the abstract category nodes a raw question retrieves.
2. **Coverage termination.** The engine tracks which slots the trail has filled
   and answers on full coverage instead of a blind step cap.
3. **Backtracking.** A dead end backs out to a node with unexplored edge types.
4. **ROLES.** A set query returning every entity that plays a role, so
   intersection questions become set arithmetic.
5. **SHARED and stall escalation.** A set query for entities named by at least
   N filers; on a coverage stall the hint escalates to these queries.
6. **Opening query.** The rubric call also classifies the question's shape and
   may emit one set query that runs before step 1.

Scores on the v4 suite by configuration (single runs):

| Configuration | Score of 8 | Note |
| --- | --- | --- |
| Temperature above 0 | 5.07 | Not reproducible |
| Temperature 0, before build 5 | about 4.0 | Estimate |
| Temperature 0, build 5 ungated | 3.51 | The escalation over-fired |
| Temperature 0, build 5 gated | 5.50 | Best strictly graded |
| Temperature 0, build 6 | about 3.85 | One noisy sample |

What this supports: the layered engine is clearly better than the original
(5.50 against 3.25). It does not support ranking the individual builds; their
differences are inside the noise. One specific finding was recorded: a trigger
that escalated whenever the model repeated a verb misfired on productive
drilling and broke three questions, so it was gated out.

`hop_v3` is the same engine in one self-contained file, retargeted at the
predicate vocabulary of `sec10k_pred`. A batch on 2026-07-28 scored about 5.8
of 8 on the pred suite. The failures were an absence-verification stall (PQ5:
the model could not prove a filer discloses no China revenue figure, so it
kept hunting), a sweep that ran out of steps (PQ4), and one empty answer
(PQ3).

`hop_v4` added one action for the PQ5 failure: SPLITS, which returns all of a
filer's quantified revenue breakdowns in one shot, where an empty table counts
as proof of absence. PQ5 still failed in both scoring runs made during this
cleanup, each time by running out of steps, so that fix is not confirmed.

**Decision:** `hop_v4` is the engine. `hop_v3` is kept beside it; the earlier
engines were removed.

### Approaches that were dropped

- **Structured-query layer.** One call routed the question to one of five
  hand-written query templates over the graph tables, a deterministic query
  ran, and a second call composed the answer. It was fast (2 to 5 seconds a
  question) and answered the v2 questions it had templates for. On the v4 suite
  it scored 0.33 of 8: the router picked the wrong template or filled it with
  an unknown entity. The templates were the bottleneck, not the data. A
  free-SQL variant without templates was started; no score was recorded for it.
- **Shared-evidence search.** Local search decomposed into sub-questions that
  write the entities they find to a shared store, so later sub-questions are
  primed with what earlier ones found. It was implemented with a self-test; no
  suite score was recorded for it in the files that were kept.
- **Predicates from clustering.** Clustering relationship descriptions to
  discover relation types found topics, not predicates, on the first attempt.
  Having the model emit a label from a fixed list at extraction time worked
  instead: only about 0.1% of facts came out untyped in `sec10k_pred`. The
  typed edges are what the ROLES, SHARED and SPLITS actions run on.

## Build recipe decisions (November and December 2026)

These were measured on Gemma (`google/gemma-4-26b-a4b-it` through OpenRouter).
The small tests use 8 evenly spaced chunks of the Skyworks filing; the same 8
chunks exist in `sec10k_pred`.

### Conversational gleaning, not stateless

Gleaning is the follow-up call that asks the model what it missed. The
conversational form resends the first answer and asks for more; the stateless
form sends the original prompt plus a short list of what was already found.

- A whole-pipeline comparison could not separate them: two runs of the same
  mode shared 133 relationship pairs, with 118 and 88 found by only one of
  them.
- A paired test re-asked the same 16 relationship-pass gleaning questions in
  both modes. Stateless found 0.77 fewer new pairs per question, with a
  standard error of 0.90: a tie. It was higher in 7 questions and lower in 9.
- Stateless used about 13% fewer input tokens and repeated fewer records.
  Neither mode came near the context window.

**Decision:** conversational, since there was no measured gain from switching.
The stateless mode stays in the library as an option, and now lists the
predicate labels already recorded for each pair.

### A relationships-only gleaning prompt for the relationship pass

The generic "continue" prompt asks for missed entities and relationships. A
paired test on the same 16 questions, three answers per prompt:

| Per gleaning answer | Generic prompt | Relationships-only |
| --- | --- | --- |
| New pairs | 6.6 | 8.3 |
| Repeats of a pair and label already found | 2.2 | 2.4 |
| Entity records emitted | 0 | 0 |

The relationships-only prompt found 1.67 more new pairs per question (standard
error 0.77; higher in 11 questions, lower in 2, tied in 3). The new pairs were
counted, not checked for correctness. The original reason for the change, that
the generic prompt wastes output on entity records, did not hold: the model
emitted none under either prompt.

**Decision:** keep the relationships-only prompt.

### A capped entity list in the relationship pass

The relationship pass shows the model a list of known entity names so it reuses
them. The full list grows with the corpus, so `entity_list_max: 150` gives each
chunk the names that occur in it plus the nearest others by embedding.

A full build with the cap, against `sec10k_pred` (full list):

| | `sec10k_pred` | Build with the cap |
| --- | --- | --- |
| Entities | 3,444 | 2,929 |
| Relationships | 5,015 | 5,904 |
| Pred suite, run 1 | 3.5 of 8 | 4.9 of 8 |
| Pred suite, run 2 | 4.75 of 8 | 4.8 of 8 |

The two indexes cannot be separated on the suite. One cost of the cap was
found: with the full list the model happened to reuse one spelling of
GlobalFoundries across filings, and with the cap one chunk's list held only a
different spelling, so the company split into separate nodes. That led to the
next decision.

**Decision:** keep the cap, and fold spelling variants explicitly.

### Spelling variants are merged before the cross-chunk merge

The cross-chunk merge groups records on the exact title, so "GLOBAL FOUNDRIES"
and "GLOBALFOUNDRIES" became two nodes, each with part of the descriptions and
edges. `merge_name_variants` renames variants to one representative on the raw
per-chunk records, before that merge, so the merged entity is summarised once
from all of its descriptions. Two titles are variants when they match after
ignoring case, spacing, punctuation and legal suffixes. Entity type and source
document do not restrict a merge, and a name typed more than one way gets a
single type.

Replayed over the raw records of the capped build (no model calls):

| | Plain merge | With the variant merge |
| --- | --- | --- |
| Entity titles | 2,680 | 2,597 |
| Relationship pairs | 5,904 | 5,617 |
| Titles carrying two or more types | 86 | 0 |

It folded 201 spellings into 170 names. All 170 groups were read and no wrong
merge was found. On the 8 sample chunks, run live, it folded 2. It does not
catch misspellings or abbreviations (a company's ticker-style short name
against its full name); a second tier that proposes pairs by embedding
similarity and has the model judge them was designed but not built.

The hop engine also folds variants at query time, which fixed the
GlobalFoundries question on an index built without the merge.

### Smaller changes

- **Temperature 0** for extraction, as in the reference build. The relationship
  passes skip a chunk whose prompt is unchanged, which assumes it.
- **Failed summaries are no longer checkpointed.** A summary call that failed
  was saved as its fallback text, and a resumed run kept it. Now a resumed run
  retries it and the log reports how many fell back.
- **Summarise prompt wording.** The scoped summarise prompt the build uses is
  the built-in one, because the workspace prompt file has no fragment
  placeholder. Its role line and its examples of a "condition" were reworded
  for company filings. Summaries of earlier builds were written under the
  previous wording.

## The full build with the final recipe (December 2026)

One full six-filer build with everything above switched on (capped entity
list, variant merge, temperature 0, conversational gleaning, the reworded
summarise prompt), from an empty cache. It took 27 minutes: 15 for extraction
and summaries, 7 for local embeddings and 4 for community reports.

| | Build with the cap only | Final recipe |
| --- | --- | --- |
| Entities | 2,929 | 2,404 |
| Relationships | 5,904 | 5,146 |
| Communities and reports | 149 | 159 |
| Scoped claims | 924 | 949 |
| Edge claims | 19,321 | 25,824 |
| Entities typed `UNKNOWN` | 188 | 47 |

The live variant merge folded 85 spellings into 80 names, fewer than the 201
the replay found, which fits the relationship passes now being shown one
spelling. No title appears twice. One community report came back as broken
JSON and was regenerated by re-running the report and embedding stages. Three
things changed at once against the earlier build, so the table cannot credit
any one of them.

### The pred suite on both builds

Two runs per index with the same engine version, graded by hand with each gold
row as a strict fraction:

| Question | Final, run 1 | Final, run 2 | Cap only, run 1 | Cap only, run 2 |
| --- | --- | --- | --- | --- |
| PQ1 Samsung multi-role | 0.75 | 0.75 | 1.0 | 0 |
| PQ2 Assembly-and-test providers | 0 | 0.75 | 0.5 | 0.75 |
| PQ3 Starboard chain | 1.0 | 1.0 | 1.0 | 1.0 |
| PQ4 Customer concentration | 0.1 | 0.1 | 0.4 | 0.25 |
| PQ5 China exposure | 0 | 0 | 0 | 0 |
| PQ6 GlobalFoundries | 1.0 | 1.0 | 1.0 | 1.0 |
| PQ7 Texas Instruments | 0.5 | 1.0 | 0.5 | 0 |
| PQ8 Skyworks and Qorvo merger | 1.0 | 1.0 | 1.0 | 1.0 |
| **Total of 8** | **4.35** | **5.6** | **5.4** | **4.0** |

The averages (about 5.0 against 4.7) are closer than two runs of one index, so
the final recipe is not measurably better or worse on this suite. Of the two
later questions, PQ9 was answered correctly in all four runs and PQ10 in none
(two answers named Apple, which is a filer; two ran out of steps).

The query logs show where the points went, and it is mostly the engine, not the
index:

- Both indexes hold the gold facts that were missed.
- Some were shown to the model and left out of the answer (Samsung as a
  Qualcomm customer; STATS ChipPAC).
- Some were never reached by any action: Cirrus Logic's 91% Apple share in all
  four runs, and Apple's Greater China figure in all four.
- Two of four PQ7 answers counted Broadcom, a filer, as a non-filer.

## Query engine fixes (December 2026)

- **Query logs.** Every hop question writes a record under
  `<index>/query_runs/` with each model call: prompt, reply, action,
  observation and the rubric slots after the step. The pipeline visualizer
  reads them.
- **An answer that was not an answer.** The first logged run ended with the
  model echoing the action menu's description of ANSWER instead of writing an
  answer, and the engine accepted it. The engine now asks once for the answer
  itself, or drops the echoed line when a real answer follows. A bare ANSWER
  used to crash the engine; it is handled the same way.
- **Rubric coverage is self-reported.** A slot counts as filled when the model
  says so. The engine does not check the claim against the trail.

## Open questions

- PQ5 (which filers quantify China revenue) has not been answered in any
  scoring run, and PQ10 in none of four.
- Ranking two indexes on the pred suite needs several runs per question.
- The second tier of the variant merge is not built. Samsung is still two
  nodes (`SAMSUNG` and `SAMSUNG ELECTRONICS CO., LTD.`): different names, not
  spellings.
- The engine's misses above (facts shown but omitted, filers counted as
  non-filers, figures never reached) are not addressed.

## Files removed in the December 2026 cleanup

Removed because they were broken, superseded, or finished one-off experiments
that nothing else referenced. What they established is recorded above.

### Superseded engines and their runners

| File | What it was |
| --- | --- |
| `experiments/hop_traversal.py` | The first hop engine: six actions over the graph |
| `experiments/hop_v2.py` | The layered engine, builds 1 to 6 |
| `experiments/hop_predsplit.py` | An earlier fork of `hop_v2` (builds 1 to 4) |
| `experiments/hop_v3.py`, `experiments/hop_v4.py` | Older copies of the engines that now live in `query/hop/` |
| `experiments/multiquery_local.py` | Older copy of `query/multiquery_local.py` |
| `experiments/shared_evidence.py` | The shared-evidence search experiment |
| `experiments/nrun_v4.py` | Ran the v4 suite N times per engine to measure run-to-run spread |
| `experiments/run_sec10k_eval.py` | Runner for the v1, v2 and v4 suites over `sec10k_v1` |

### Structured-query experiment

| File | What it was |
| --- | --- |
| `experiments/structquery_eval.py`, `experiments/structquery_freesql.py` | The template router and the free-SQL variant. Both imported an engine package that was not in the repository |
| `experiments/structquery_results.md` | Answers and timings on the v2 suite |

### One-off scripts

| File | What it was |
| --- | --- |
| `experiments/run_pred_extract.py` | Built `sec10k_pred` (the same recipe is now in `settings.yaml`) |
| `experiments/pred_reliability.py` | Measured how reliably the model emits a valid predicate label |
| `experiments/pred_trace.py` | Traced cross-company chunks through extraction with provenance |
| `experiments/relationship_clusters.py` | Clustered relationship descriptions to look for emergent predicates |
| `experiments/query_claims_eval.py` | Tested whether edge claims help local search |
| `experiments/check_scope_keys.py` | Checked that corpus filenames parse into company and fiscal-year scope keys |
| `experiments/compare_graph_stats.py` | Density and noise statistics across built indexes |
| `experiments/restore_finalize.py` | Restored entity ids after a raw-graph dump overwrote them |
| `experiments/probe_sec10k_smoke.py` | Three gold-anchored questions against a one-filing smoke index |
| `experiments/build_eval_site.py` | Rendered eval results into a single HTML page |
| `export_to_gephi.py` | Exported index tables to GEXF for Gephi |
| `scripts/compare_graphs.py` | Compared a fresh build against a reference graph after a code migration |

### Older suites and write-ups

| File | What it was |
| --- | --- |
| `experiments/sec10k_gold.md` | Gold answers of the v1 suite |
| `experiments/sec10k_gold_v2.md` | Gold answers of the v2 suite |
| `experiments/sec10k_gold_v4_crossdoc.md` | Gold answers of the v4 suite |
| `experiments/v1_questions.json`, `experiments/v4_questions.json` | The question lists of those suites |
| `experiments/sec10k_all_responses.md` | Raw answers of every method on every question over `sec10k_v1` |
| `experiments/hopv2_v4_answers.md` | `hop_v2` answers on the v4 suite by configuration (the table above) |
| `experiments/sec10k_v4_best_and_vectorfail.md` | Best answer per v4 question and where vector retrieval failed |

### The first index

| File | What it was |
| --- | --- |
| `experiments/sec10k_v1/` (32 files, 13 MB) | The 12-filer index with untyped relationships, its prompts and settings |

### A/B harness

| File | What it was |
| --- | --- |
| `ab/run.py`, `ab/compare.py`, `ab/archive.py`, `ab/backfill_prompts.py` | Ran a question battery against two built variants and compared the answers. The default question file was no longer in the repository |
| `ab_test/` and `tests/ab_test/` | A second comparison harness (graph diff, entity inspection, an answer judge) and its tests. Its default query file was no longer in the repository |
| `AB_SPEC.md` | The build specification the first harness was written from |

`ab/index.py` is kept: the build scripts use it to point a build at a variant
folder.

### Planning document

| File | What it was |
| --- | --- |
| `INDEXING_V4_PORT_PLAN.md` (repository root) | A staged plan for porting the two-phase extraction pipeline into another GraphRAG checkout. The port is done |

## Kept, with a changed default

These pointed at `sec10k_v1` and now point at `sec10k_pred`:

- `experiments/ab_stateless_gleaning.py` and its paired version: the gleaning
  tests above. The 8 sample chunks are identical in both indexes.
- `experiments/dump_raw_graph.py`, `experiments/edge_claims.py`: default index.
- `experiments/fetch_edgar_basket.py`: now writes to its own scratch folder.
