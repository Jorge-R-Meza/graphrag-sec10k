# sec10k_pred question suite — gold answers

8 questions designed 2026-07-28 from a deterministic exploration of the
sec10k_pred graph (edge_claims + roles index; no LLM involved in design).
Corpus: 6 filers — AAPL, AVGO, CRUS, QCOM, QRVO, SWKS. Every gold fact below
is verified against `edge_claims.parquet` statements (source-grounded, not
model-recalled). Run with `python -m query.hop.v4 --pqN` from `my-project/`.

Design target: each question exercises a regime measured to be hard for vector
RAG on this corpus family — multi-role intersections, cross-filer completeness
sweeps, no-lexical-anchor chains, and identity-stripped disclosures (chunks say
"the Company"/"Parent"; the ticker lives only in the doc id).

---

## PQ1 [MULTI-ROLE INTERSECTION — Samsung]
**One counterparty appears in this corpus simultaneously as a major customer of
multiple filers, a primary foundry supplier to one of them, and a competitor
pursuing vertical integration against that same filer. Which company, and name
each role with the filer that discloses it?**

Gold: **SAMSUNG ELECTRONICS**
| Role | Filer(s) | Detail |
|---|---|---|
| Customer | QCOM | one of Qualcomm's largest mobile handset customers; ≥10% of consolidated FY2025 revenues |
| Customer | QRVO, SWKS | QRVO customer; "key customer" of Skyworks |
| Foundry supplier | QCOM | "one of Qualcomm's primary foundry suppliers" (digital, analog/mixed-signal, RF, PM ICs) |
| Competitor | QCOM | "vertically integrating" / "develops its own integrated circuit products" |

Trap: the graph splits SAMSUNG / SAMSUNG ELECTRONICS / SAMSUNG ELECTRONICS
CO., LTD. — an answer that finds only one alias's roles is partial.
Why vector-hard: the roles live in different sections of QCOM's filing plus
two other filings; no single chunk states the multi-role fact.

## PQ2 [SHARED-COUNTERPARTY SWEEP — OSATs]
**Which third-party assembly-and-test providers are disclosed by more than one
filer in this corpus, and which filers name each?**

Gold (3, each named by AVGO + CRUS + QCOM):
- **ADVANCED SEMICONDUCTOR ENGINEERING (ASE)** — AVGO ("third-party CM for assembly and test"), CRUS, QCOM ("primary semiconductor assembly and test supplier")
- **AMKOR TECHNOLOGY** — AVGO, CRUS, QCOM
- **SILICONWARE PRECISION INDUSTRIES (SPIL)** — AVGO, CRUS, QCOM

- **STATS CHIPPAC** — CRUS ("STATS ChipPAC Pte. Ltd.") + QCOM ("STATSChipPAC")
  — ADDED 2026-07-29 after document verification; the original gold missed it.

Trap 1: TSMC — its CRUS/QCOM roles are wafer foundry, so listing it as a
SHARED OSAT is a category error; but AVGO's own A&T CM list DOES include TSMC
(and Foxconn), so crediting TSMC as AVGO-only A&T is defensible.
Trap 2 (alias split, measured): the graph holds STATS twice — "STATS CHIPPAC
PTE. LTD." (CRUS) vs "STATSCHIPPAC" (QCOM) — a one-space name variance that
suffix-stripping cannot fold, so SHARED set queries see two 1-filer nodes and
miss it. Both hop runs scored "perfect" pre-correction were actually 3/4.
Single-filer completions: SFA Semicon (CRUS only), Foxconn (AVGO only).
Why vector-hard: one-liner mentions across three documents; each chunk names
the OSAT but the filer identity is stripped ("we use...").

## PQ3 [NO-ANCHOR ACTIVIST CHAIN — Starboard]
**An activist investment firm holds roughly 8% of one filer, has an affiliated
director on that filer's board, and its affiliates agreed to vote in favor of
that filer's acquisition by another company in this corpus. Name the firm, the
director, the stake, and both companies.**

Gold: **STARBOARD VALUE L.P.**; director **PETER FELD** (SBV-designated at
Qorvo); **~8% of Qorvo's shares as of Oct 24, 2025**; acquisition of **QORVO
by SKYWORKS** (Voting and Support Agreement in connection with the Merger
Agreement).
Trap: the evidence is disclosed in the SWKS filing (acquirer side) — a reader
anchored on Qorvo's own doc misses the stake/VSA detail.
Why vector-hard: the question contains no company name, ticker, or "Starboard"
anchor; retrieval must arrive via the role structure.

## PQ4 [CUSTOMER-CONCENTRATION RANKING]
**Which filers disclose that a single end customer accounts for a large share
of their revenue? Rank them by that share, naming the customer and the
percentage for each.**

Gold (all the customer is Apple, except QCOM which also names Samsung):
| Rank | Filer | Share | Detail |
|---|---|---|---|
| 1 | CRUS | **~91%** of net sales FY2026 (89% FY2025, 87% FY2024) | Apple, end customer |
| 2 | QRVO | **~50%** of revenue FY2026 (47% FY2025) | Apple, via contract manufacturers |
| 3 | SWKS | **>10%** | Apple, across smartphones/tablets/computers/watches |
| 3 | QCOM | **≥10%** FY2025 | Apple, Samsung, AND Xiaomi each ≥10% (Xiaomi is the easy miss) |

Trap (amended 2026-07-28 after a work-laptop run surfaced the AVGO claim):
AAPL discloses no single-customer concentration — including it is fabrication.
AVGO is a *category trap*, not a fabrication: it discloses "direct sales to
one semiconductor solutions customer, **which is a distributor**, accounted
for 32% of net revenue in fiscal 2025 (28% FY2024)" — a single customer but a
CHANNEL, not an END customer (AVGO's end-customer figure is only the aggregate
top-five ≈40%). Listing AVGO at 32% labeled as a distributor = half credit;
calling it an end customer (or attaching Apple to it) = 0 for that row.
QRVO's exposure is *via contract manufacturers*; crediting the CMs as the
customer is the same mechanism error.
Why vector-hard: completeness sweep + cross-doc numeric ranking; the 91% and
50% figures live in different filings' concentration boilerplate.

## PQ5 [MECHANISM-DIFFERENTIATED CHINA EXPOSURE]
**Which filers quantify their China revenue exposure with figures, and what
distinct form does each disclosure take?**

Gold (AMENDED 2026-07-28 — the SPLITS audit + source check found a fourth
quantified filer the original gold missed; the "QRVO has no figure" trap was
WRONG): 3 quantified filers, three different mechanisms:
- **AVGO** — geographic shipments: China (incl. Hong Kong) = **17% of net
  revenue FY2025, 20% FY2024**
- **AAPL** — reportable segment: Greater China net sales **$64,377M in 2025,
  down 4%** (lower iPhone sales, partially offset by Mac)
- **QRVO** — geographic, by customer location: international sales were ~37%
  of fiscal 2026 revenue, **"of which approximately 13%"** was attributable to
  customers located in China — i.e. **~13% of INTERNATIONAL sales ≈ ~4.8% of
  total revenue**. DENOMINATOR TRAP (found 2026-07-30): the edge claim says
  "13% of Qorvo's fiscal 2026 revenue" — extraction dropped the "of which"
  scope and promoted the denominator to total revenue (~2.7x overstatement).
  An answer citing "13% of revenue" inherits the artifact: half credit;
  correct scoping (13% of international / ~5% of total) = full credit.

Trap: **QCOM is the qualitative trap** — it discloses concentration in
"Chinese OEMs" but NO figure; listing QCOM *with* a number is fabrication,
mentioning it as qualitative-only is a bonus, counting it as a quantified
filer is a miss. CRUS/SWKS discuss China risk with no quantified split —
listing them with figures is fabrication. Conflating AVGO's shipment
percentage with AAPL's segment dollars is a mechanism error.
History: the original gold listed QCOM as the third mechanism and called a
QRVO figure fabrication — backwards on both; the home hop_v2_pred run
"stalled hunting a QRVO figure that doesn't exist" was hunting one that DOES
exist (its `EDGES QRVO | ...` failed because QRVO doesn't resolve to the
QORVO node).
Why vector-hard: the mechanism differentiation is graded; "China revenue"
retrieves risk-factor boilerplate from all six filers.

## PQ6 [SHARED FOUNDRY + DIFFERENTIATOR — GlobalFoundries]
**Two filers name the same wafer foundry as a primary supplier, and one of them
signed a capacity reservation and wafer supply agreement with it. Which
foundry, which filers, which filer signed the agreement, and where does that
foundry fabricate its wafers?**

Gold: **GLOBALFOUNDRIES**; named a primary foundry supplier by **CRUS and
QCOM**; **CRUS** signed the Capacity Reservation and Wafer Supply Commitment
Agreement (fiscal 2022); fabrication in **Singapore** (for Cirrus Logic).
Trap: TSMC is the more prominent shared foundry (AVGO/CRUS/QCOM) but has no
capacity-reservation agreement claim — the differentiator selects
GlobalFoundries.
Why vector-hard: 2-hop join (shared-supplier set ∩ agreement fact) plus a
location fact from a third chunk.

## PQ7 [NON-FILER COMPETITOR SWEEP — Texas Instruments]
**Which company is named as a competitor by the most filers in this corpus
while not being a filer itself, and which filers name it?**

Gold: **TEXAS INSTRUMENTS** — named by **4 filers**: CRUS ("primary
competitor"), QCOM, QRVO ("primary competitor of the HPA segment"), SWKS.
Runner-up (not the answer): NXP Semiconductors at 3 (QCOM, QRVO, SWKS).
Trap: the counting must exclude filers naming each other (e.g. Broadcom,
Qualcomm appear as competitors but are filers).
Why vector-hard: requires a complete competitor census across all six filings
and a count — classic completeness-sweep regime where retrieval truncation
loses filers.

## PQ8 [CORPUS-INTERNAL MERGER, CROSS-DOC]
**Two filers in this corpus are merging with each other. Which two, who is
acquiring whom, when was the merger agreement signed, and which acquisition
subsidiaries are involved?**

Gold: **SKYWORKS acquires QORVO**; Merger Agreement dated **October 27,
2025**; structured as First Merger + Second Merger via **COMET ACQUISITION
CORP.** and **COMET ACQUISITION II, LLC**.
Trap: direction of acquisition — both filings describe "the Mergers" from
opposite sides with identity-stripped language ("the Company", "Parent");
getting acquirer/target backwards is the graded failure.
Why vector-hard: the cleanest single statement of the full structure requires
synthesizing both filings' merger sections; each side's chunks alone are
ambiguous about who is Parent.

---

Scoring suggestion (mirrors the v4 rubric): 1 point per gold row/slot;
fabricated filer or mechanism-swap = -1; alias-partial (PQ1) or
direction-flip (PQ8) = half credit at most.

## PQ9 [DUAL-CUSTOMER INTERSECTION — Apple ∩ Samsung] (added 2026-07-28)
**Which filers count BOTH Apple and Samsung among their disclosed customers?**

Gold: **QCOM, QRVO, SWKS** (each has Apple CUSTOMER_OF claims and Samsung
CUSTOMER_OF claims — Samsung via its alias nodes SAMSUNG / SAMSUNG ELECTRONICS).
Trap: CRUS is Apple-only — its ~91% Apple concentration makes it the salience
magnet, but it discloses no Samsung customer relationship; listing CRUS is the
graded error. AAPL/AVGO belong to neither.
Why vector-hard: requires a complete customer census across multiple
identity-stripped filings AND an intersection; retrieval saturates on the
famous Apple-concentration chunks.
Deterministic path: ROLES CUSTOMER_OF, intersect the Apple and Samsung rows
(union Samsung aliases).

## PQ10 [CROSS-FILER MULTI-ROLE — Google] (added 2026-07-28; wording amended 2026-07-29)
**One technology company — not itself a filer in this corpus — is disclosed as
a key customer by one filer, while a different filer discloses a licensing
partnership with it, a revenue dependency on that partnership, and ongoing
antitrust litigation surrounding that partnership. Which company, and which
filer discloses each side?**

(Original wording lacked the not-a-filer clause and said "litigation
surrounding it" — a work run 2026-07-29 showed hop answering APPLE, which
semi-legitimately satisfies the loose reading: Apple is a key customer of 4
filers, QCOM discloses licensing + revenue dependency on Apple, and AAPL's own
filing carries the DOJ monopolization suit against Apple. Apple is also the
corpus salience hub, so seeds land there first. The two added constraints kill
that reading: AAPL is a filer, and the DOJ-v-Apple suit doesn't surround any
partnership. If demoing with the OLD wording, grade "Apple" as a
near-miss/ambiguity artifact, not a fabrication.)

Gold: **GOOGLE** —
- **SWKS**: "Google is a key customer of Skyworks Solutions" (CUSTOMER_OF)
- **AAPL**: licensing arrangements to offer Google search services on Apple
  platforms (PARTNER_OF); services revenue at risk if antitrust remedies
  prohibit Google's commercial terms for search distribution (DEPENDS_ON);
  DOJ appeal of the court order on Google's antitrust violations (PARTY_TO)

Trap: subject inversion — the antitrust/search-deal chunks are all in AAPL's
filing, so a retrieval reader tends to answer "Apple"; and the SWKS customer
fact is a one-liner in a different document entirely.
Grading nuances (verified 2026-07-29 vs raw text — Google appears in ONLY
these two filings; all four other filers have zero mentions):
- The graph stores the dependency edge as GOOGLE -DEPENDS_ON-> APPLE but the
  statement (and filing) say Apple's revenue is what's at risk — an answer
  phrased "Google depends on Apple" is an extraction artifact, grade substance.
- Apple is NOT a party to the antitrust case: the PARTY_TO edges are
  DOJ/D.C. District Court ↔ Google. Chain per filing: Google found in
  violation Aug 5, 2024 → court-ordered remedies → both DOJ and Google
  appealing → reversal could impose the proposed remedy prohibiting Google
  from offering Apple commercial terms for search distribution. "Apple is
  party to the suit" = overstatement.
Why vector-hard: the PQ1 pattern split across TWO filers — no chunk contains
both sides; the join is cross-document by construction.
Deterministic path: multi-role entity in the roles index (CUSTOMER_OF=SWKS +
PARTNER_OF/DEPENDS_ON/PARTY_TO=AAPL).
