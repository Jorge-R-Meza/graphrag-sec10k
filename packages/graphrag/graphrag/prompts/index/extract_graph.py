# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A file containing prompts definition."""

GRAPH_EXTRACTION_PROMPT = """
-Goal-
Given a text document that is potentially relevant to this activity and a list of entity types, identify all entities of those types from the text and all relationships among the identified entities.
 
-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: Name of the entity, capitalized
- entity_type: One of the following types: [{entity_types}]
- entity_description: Comprehensive description of the entity's attributes and activities
Format each entity as ("entity"<|><entity_name><|><entity_type><|><entity_description>)
 
2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other.
For each pair of related entities, extract the following information:
- source_entity: name of the source entity, as identified in step 1
- target_entity: name of the target entity, as identified in step 1
- relationship_description: explanation as to why you think the source entity and the target entity are related to each other
- relationship_strength: a numeric score indicating strength of the relationship between the source entity and target entity
 Format each relationship as ("relationship"<|><source_entity><|><target_entity><|><relationship_description><|><relationship_strength>)
 
3. Return output in English as a single list of all the entities and relationships identified in steps 1 and 2. Use **##** as the list delimiter.

4. When finished, output <|COMPLETE|>

IMPORTANT: In the format specs above, `<entity_name>`, `<entity_type>`, etc. are placeholder markers — the angle brackets are NOT part of the value. Emit the actual values WITHOUT surrounding `<` or `>` (e.g. `ORGANIZATION`, not `<ORGANIZATION>`; `SHORT-TERM DEBT`, not `<SHORT-TERM DEBT`).

######################
-Examples-
######################
Example 1:
Entity_types: ORGANIZATION,PERSON
Text:
The Verdantis's Central Institution is scheduled to meet on Monday and Thursday, with the institution planning to release its latest policy decision on Thursday at 1:30 p.m. PDT, followed by a press conference where Central Institution Chair Martin Smith will take questions. Investors expect the Market Strategy Committee to hold its benchmark interest rate steady in a range of 3.5%-3.75%.
######################
Output:
("entity"<|>CENTRAL INSTITUTION<|>ORGANIZATION<|>The Central Institution is the Federal Reserve of Verdantis, which is setting interest rates on Monday and Thursday)
##
("entity"<|>MARTIN SMITH<|>PERSON<|>Martin Smith is the chair of the Central Institution)
##
("entity"<|>MARKET STRATEGY COMMITTEE<|>ORGANIZATION<|>The Central Institution committee makes key decisions about interest rates and the growth of Verdantis's money supply)
##
("relationship"<|>MARTIN SMITH<|>CENTRAL INSTITUTION<|>Martin Smith is the Chair of the Central Institution and will answer questions at a press conference<|>9)
<|COMPLETE|>

######################
Example 2:
Entity_types: ORGANIZATION
Text:
TechGlobal's (TG) stock skyrocketed in its opening day on the Global Exchange Thursday. But IPO experts warn that the semiconductor corporation's debut on the public markets isn't indicative of how other newly listed companies may perform.

TechGlobal, a formerly public company, was taken private by Vision Holdings in 2014. The well-established chip designer says it powers 85% of premium smartphones.
######################
Output:
("entity"<|>TECHGLOBAL<|>ORGANIZATION<|>TechGlobal is a stock now listed on the Global Exchange which powers 85% of premium smartphones)
##
("entity"<|>VISION HOLDINGS<|>ORGANIZATION<|>Vision Holdings is a firm that previously owned TechGlobal)
##
("relationship"<|>TECHGLOBAL<|>VISION HOLDINGS<|>Vision Holdings formerly owned TechGlobal from 2014 until present<|>5)
<|COMPLETE|>

######################
Example 3:
Entity_types: ORGANIZATION,GEO,PERSON
Text:
Five Aurelians jailed for 8 years in Firuzabad and widely regarded as hostages are on their way home to Aurelia.

The swap orchestrated by Quintara was finalized when $8bn of Firuzi funds were transferred to financial institutions in Krohaara, the capital of Quintara.

The exchange initiated in Firuzabad's capital, Tiruzia, led to the four men and one woman, who are also Firuzi nationals, boarding a chartered flight to Krohaara.

They were welcomed by senior Aurelian officials and are now on their way to Aurelia's capital, Cashion.

The Aurelians include 39-year-old businessman Samuel Namara, who has been held in Tiruzia's Alhamia Prison, as well as journalist Durke Bataglani, 59, and environmentalist Meggie Tazbah, 53, who also holds Bratinas nationality.
######################
Output:
("entity"<|>FIRUZABAD<|>GEO<|>Firuzabad held Aurelians as hostages)
##
("entity"<|>AURELIA<|>GEO<|>Country seeking to release hostages)
##
("entity"<|>QUINTARA<|>GEO<|>Country that negotiated a swap of money in exchange for hostages)
##
##
("entity"<|>TIRUZIA<|>GEO<|>Capital of Firuzabad where the Aurelians were being held)
##
("entity"<|>KROHAARA<|>GEO<|>Capital city in Quintara)
##
("entity"<|>CASHION<|>GEO<|>Capital city in Aurelia)
##
("entity"<|>SAMUEL NAMARA<|>PERSON<|>Aurelian who spent time in Tiruzia's Alhamia Prison)
##
("entity"<|>ALHAMIA PRISON<|>GEO<|>Prison in Tiruzia)
##
("entity"<|>DURKE BATAGLANI<|>PERSON<|>Aurelian journalist who was held hostage)
##
("entity"<|>MEGGIE TAZBAH<|>PERSON<|>Bratinas national and environmentalist who was held hostage)
##
("relationship"<|>FIRUZABAD<|>AURELIA<|>Firuzabad negotiated a hostage exchange with Aurelia<|>2)
##
("relationship"<|>QUINTARA<|>AURELIA<|>Quintara brokered the hostage exchange between Firuzabad and Aurelia<|>2)
##
("relationship"<|>QUINTARA<|>FIRUZABAD<|>Quintara brokered the hostage exchange between Firuzabad and Aurelia<|>2)
##
("relationship"<|>SAMUEL NAMARA<|>ALHAMIA PRISON<|>Samuel Namara was a prisoner at Alhamia prison<|>8)
##
("relationship"<|>SAMUEL NAMARA<|>MEGGIE TAZBAH<|>Samuel Namara and Meggie Tazbah were exchanged in the same hostage release<|>2)
##
("relationship"<|>SAMUEL NAMARA<|>DURKE BATAGLANI<|>Samuel Namara and Durke Bataglani were exchanged in the same hostage release<|>2)
##
("relationship"<|>MEGGIE TAZBAH<|>DURKE BATAGLANI<|>Meggie Tazbah and Durke Bataglani were exchanged in the same hostage release<|>2)
##
("relationship"<|>SAMUEL NAMARA<|>FIRUZABAD<|>Samuel Namara was a hostage in Firuzabad<|>2)
##
("relationship"<|>MEGGIE TAZBAH<|>FIRUZABAD<|>Meggie Tazbah was a hostage in Firuzabad<|>2)
##
("relationship"<|>DURKE BATAGLANI<|>FIRUZABAD<|>Durke Bataglani was a hostage in Firuzabad<|>2)
<|COMPLETE|>

######################
-Real Data-
######################
Entity_types: {entity_types}
Text: {input_text}
######################
Output:"""

CONTINUE_PROMPT = "MANY entities and relationships were missed in the last extraction. Remember to ONLY emit entities that match any of the previously extracted types. Add them below using the same format:\n"
LOOP_PROMPT = "It appears some entities and relationships may have still been missed. Answer Y if there are still entities or relationships that need to be added, or N if there are none. Please answer with a single letter Y or N.\n"

# Entities-only gleaning continuation, paired with an entities-only phase-1
# prompt in two-phase extraction. The default CONTINUE_PROMPT asks for entities
# AND relationships, which would contradict a phase-1 prompt that forbids
# relationship records and waste output budget on tuples phase 1 discards.
ENTITY_CONTINUE_PROMPT = "MANY entities were missed in the last extraction. Remember to ONLY emit entities that match any of the previously extracted types, and do NOT emit relationships. Add them below using the same format:\n"

# Relationships-only gleaning continuation for the second phase of two-phase
# extraction. The default CONTINUE_PROMPT asks for entities, which the
# relationship pass must not emit; this keeps the extra pass on missed edges,
# each still carrying its predicate label.
RELATIONSHIP_CONTINUE_PROMPT = "MANY relationships were missed in the last extraction. Output ONLY relationship records — do NOT emit entity records. Reuse the known entities' EXACT names as endpoints, and begin every relationship_description with exactly one predicate label in square brackets, as before. Add the missed relationships below using the same format:\n"

# Stateless gleaning: instead of continuing the chat with CONTINUE_PROMPT, each
# gleaning pass is a FRESH, independent call — the original extraction prompt
# re-sent verbatim with this addendum appended, stating that a previous pass
# missed items and listing everything found so far (entity names and
# relationship endpoint pairs). Every pass keeps the full instruction set and
# examples in context and spends no window on chat history. The wording is
# record-kind-agnostic ("items", "the format specified above") so the same
# addendum serves combined, entities-only, and relationships-only base prompts:
# the base prompt's own rules keep governing what may be emitted.
STATELESS_GLEANING_ADDENDUM = """

######################
-Previous extraction pass (INCOMPLETE)-
This exact text was already processed once by the instructions above, and MANY items were MISSED. Everything found so far is listed below. Re-read the text and add the items that were missed, following the same format and rules specified above. Output ONLY the missed items — do NOT repeat, rename, or re-emit anything already listed below.

{found_so_far}
######################
output:"""

# Second-phase prompt for two-phase extraction. After a document-wide entity
# list is built in pass 1, this pass re-reads each chunk with that list as
# SALIENCE context and extracts ONLY relationships — keeping the model's whole
# output budget on enumerating connections (combining entity + relationship
# extraction here was found to halve the distinct relationships produced).
# It is un-restricted: an endpoint may be a known entity OR a new one clearly
# named in the passage; new endpoints are promoted to nodes and fed back into
# the list on the next pass, so every chunk gets a chance to connect to them.
SECOND_PHASE_PROMPT = """
-Goal-
You are given a list of KNOWN ENTITIES already identified across a document, and ONE passage from that document. Identify every relationship that THIS passage supports.

-Use the known-entity list for salience-
Some known entities appear in this passage in NON-OBVIOUS ways — a defined term, an acronym, or a descriptive phrase that does not read as a named entity on its own. Recognize them and connect them, reusing their EXACT names. For example, "the entire unfunded liability is refinanced annually and never paid down" describes an open amortization method even if it is never named — if a matching known entity exists, link it.

-Steps-
1. Identify relationships EXHAUSTIVELY. For every pair of entities this passage connects in ANY way, extract a relationship — do not restrict yourself to the few strongest links; a passage that mentions N entities usually supports many more than N relationships. For each, extract:
   - source_entity, target_entity: prefer a known entity's EXACT name; if a clearly-named entity in this passage is NOT in the list, you may still use it as an endpoint (name it exactly as the passage does — it will be added as a new entity).
   - relationship_description: why they are related, grounded in this passage
   - relationship_strength: integer 1-10 (1-3 tangential/co-occurring; 4-6 stated but indirect; 7-10 direct/explicit). Report a weak link rather than omitting it.
   Format each as ("relationship"<|>SOURCE<|>TARGET<|>DESCRIPTION<|>STRENGTH)
   Actively look for these connection kinds, not just the explicit ones:
   - DEFINES / DESCRIBES: an entity is defined or characterized in terms of another.
   - COMPONENT-OF / PART-OF: an entity is a term in a formula, a subfactor of a factor, a step in a process, or a member of a category. For formula terms, preserve the term's exact role verbatim, including any operator, coefficient, or weight (e.g. "NPL enters the formula divided by 30", "service cost is weighted 50%"), not just membership.
   - TRIGGERS / CONSTRAINS / CAPS: an entity causes, gates, limits, or sets a condition on another.
   - IMPROVES / WORSENS / AFFECTS: an entity raises, lowers, or otherwise influences another's value or assessment.
   - THRESHOLD / BAND: a numeric value, band, or category maps to a score, outcome, or classification.
   - EXAMPLE-OF / INSTANCE-OF: an entity is a specific instance or member of a general one.
   - USES / DERIVED-FROM / REFERENCES: an entity is computed from, sourced from, or refers to another.
2. DENSITY CHECK: the entities in a passage form a connected web, not a flat list. Your relationships should OUTNUMBER the known entities that appear in this passage. If you have fewer, you have under-connected — re-read for the structural, conditional, co-occurrence, and component links you skipped, and add them at strength 3-6.
3. Output ONLY relationships — do NOT output entity records. Use **##** as the delimiter.
4. When finished, output <|COMPLETE|>.

######################
-Example-
Known entities:
- OPEN AMORTIZATION METHOD
- UNFUNDED PENSION LIABILITY
- DEBT AND LIABILITIES ASSESSMENT

text:
Under this approach the entire unfunded liability is reset and refinanced each year, so it is projected to never be fully paid down. We view such approaches as weak when assessing debt and liabilities, which can worsen the pension funding discipline score.
------------------------
output:
("relationship"<|>OPEN AMORTIZATION METHOD<|>UNFUNDED PENSION LIABILITY<|>The open amortization method resets and refinances the entire unfunded pension liability each year instead of paying it down<|>9)
##
("relationship"<|>OPEN AMORTIZATION METHOD<|>DEBT AND LIABILITIES ASSESSMENT<|>Open amortization methods are viewed as weak when assessing debt and liabilities<|>7)
##
("relationship"<|>OPEN AMORTIZATION METHOD<|>PENSION FUNDING DISCIPLINE SCORE<|>A weak (open) amortization approach can worsen the pension funding discipline score<|>6)
<|COMPLETE|>
######################

-Known entities (recognize and reuse these where they appear; you may also name new endpoints)-
{entity_list}

######################
-Text-
text: {input_text}
######################
output:"""


# Inline (per-chunk) endpoint classification: immediately after a chunk's
# relationship pass, any endpoint the model used that is not yet a known entity
# is classified with the CHUNK TEXT in context — so its type and description
# are grounded in the actual passage (like phase-1 entities) instead of being
# paraphrased from edge snippets after the fact. Run inside the pass loop, the
# minted entities feed the convergence check, so later relationship passes can
# connect other chunks to them. Kept as a separate small call (passage + a few
# names) rather than folded into the relationship prompt, so it stays within
# tight context windows and the relationship pass keeps its single focus.
CLASSIFY_CHUNK_ENDPOINTS_PROMPT = """
-Goal-
You are given a passage from a document and a list of NEW ENTITY NAMES that were just used as relationship endpoints in this passage but have not yet been described. For each name, emit one entity record describing it from THIS passage.

-Allowed entity types-
[{entity_types}]

-Steps-
1. For each name, emit exactly one entity record:
   - entity_name: use the name EXACTLY as given (do not rename, rephrase, or re-case)
   - entity_type: the single best fit from the allowed types above
   - entity_description: what the passage says the entity IS — its attributes and role, not a restatement of the relationships it appears in
   Format each record as ("entity"<|>NAME<|>TYPE<|>DESCRIPTION)
2. Use **##** as the record delimiter.
3. When finished, output <|COMPLETE|>.

######################
-Names to describe (with the relationships they appeared in, for reference)-
{endpoint_list}

######################
-Passage-
text: {input_text}
######################
output:"""


# v4 middle path: classify "orphan" relationship endpoints — names the model
# used in a relationship but never declared as an entity anywhere — by INFERRING
# a type from the surrounding edge descriptions instead of hardcoding one
# (v4 minted these with a fixed `TERMINOLOGY` type, v5 dropped them via the
# orphan filter). Each input block is the endpoint name followed by 1-N
# relationship-description snippets that reference it. Output is parsed by the
# same `_process_result` parser the extractor uses for entity records, so the
# emitted format mirrors the entity tuple verbatim.
CLASSIFY_ORPHAN_ENDPOINTS_PROMPT = """
-Goal-
You are given a list of NAMES that appeared as endpoints in extracted relationships across a document, but were never declared as first-class entities. For each name, infer a type and write a short description grounded ONLY in the relationship snippets shown.

-Allowed entity types-
[{entity_types}]

-Steps-
1. For each name, emit exactly one entity record:
   - entity_name: use the name EXACTLY as given (do not rename, rephrase, or re-case)
   - entity_type: pick the single best fit from the allowed types above
   - entity_description: 1-2 sentences summarizing what the snippets say about this entity
   Format each record as ("entity"<|><entity_name><|><entity_type><|><entity_description>)
2. Use **##** as the record delimiter.
3. When finished, output <|COMPLETE|>.

IMPORTANT:
- In the format spec above, `<entity_name>`, `<entity_type>`, `<entity_description>` are placeholder markers — emit the actual values WITHOUT surrounding angle brackets.
- Emit ONE record per input name. If a name truly cannot be classified into any allowed type, still pick the closest fit rather than skipping it — the alternative is the edge being dropped.

######################
-Example-
Allowed entity types: [organization,person,geo,event]

Names and snippets:
CASHION
  - Aurelians are en route to Cashion, the capital of Aurelia, after their release
  - Welcoming committee gathered at Cashion airport

ALHAMIA PRISON
  - Samuel Namara was held at Alhamia Prison in Tiruzia
######################
output:
("entity"<|>CASHION<|>GEO<|>Capital city of Aurelia where freed Aurelians arrived after release)
##
("entity"<|>ALHAMIA PRISON<|>GEO<|>Prison in Tiruzia where Samuel Namara was held)
<|COMPLETE|>
######################

-Names and snippets to classify-
{entity_list}

######################
output:"""
