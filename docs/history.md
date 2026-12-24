# Project history

How HypeRelDocRED got from v2 to v7, and the first, LLM-judged evaluation from spring 2026. The current dataset, evaluation and results are in the [README](../README.md); the numbers below are kept for the record and are not comparable with them. File paths are relative to the repository root.

## How the dataset evolved

The enrichment was built iteratively. Each round exposed problems that shaped the next one.

### v2 – v4: single-pass enrichment

Each Re-DocRED document and its existing triples were sent to the LLM, which attached qualifiers and added triples the original annotation had missed (now `archive/scripts/enrich_v2_v4.py` and `archive/scripts/enrich_v5.py`). Early versions used a looser qualifier set (including `ROLE`); v4 settled on 5W1H.

Inspecting the v4 graphs showed recurring problems:

- **Schema drift** — qualifiers outside 5W1H, and values with no information (`formerly`, `now`, `today`)
- **Invalid or wrong P-IDs** — relations mapped to non-existent or semantically wrong properties
- **Duplicates** — the same `(h, r, t)` edge more than once, and the same entity under several names (`Commonwealth` / `Commonwealth of Nations`)
- **Dropped edges** — forcing every fact onto a P-ID made the model skip relations it couldn't map
- **Fragmented graphs** — disconnected components, so a document no longer read as one graph

### v5: correction pass

A second LLM call takes the existing triples and returns **only the ones that need fixing**: wrong P-IDs, duplicate vertices to merge, duplicate edges to remove, and wrong or vague qualifiers. It is explicitly told not to add new triples, to keep each call focused. A rule-based step (`Dataset/postProcess.py`) then normalises qualifier types, drops invalid ones and removes isolated nodes.

On one example document, the correction pass took the graph from 14 edges and 14 vertices (v4) to 13 edges and 12 vertices (v5): duplicate entities were merged and a separate "Ambassador" subgraph was reconnected to New Zealand.

### v6: second pass for missing relations

GraphRAG testing showed that many answers failed because a relation was never extracted — the LLM had judged it "unimportant". v6 (`Dataset/enrich_v6.py`, built from `v4_clean`) runs two calls per document:

1. **Recall pass** — add missing relations. If a missing fact fits as a qualifier on an existing edge, attach it there; otherwise create a new triple. Vague `MISC` entities are either retyped (e.g. to `EVENT`) or demoted to a qualifier.
2. **Correction pass** — fix P-IDs, merge duplicate edges (taking into account edges that differ only in a qualifier, such as two `WHEN` values), unify entities, and remove unsupported edges.

Compared with v4 on the same document, v6 connects a previously isolated node and adds the dates, genre and award nominations that v4 missed. Side-by-side graphs are in `results/graphs/` (e.g. `kg_compare.html`).

### v7: stricter post-processing (December 2026)

`Dataset/enrich_v7.py` keeps the v6 two-call design with lightly edited prompts and tightens what is accepted, and the whole train split is regenerated with it (Qwen on ELM):

- a new triple whose head or tail cannot be found in the document is dropped (in v6, 55 of 2,641 new entities had no position in the text);
- merging two vertices moves the removed vertex's mentions into the kept one as aliases and deletes it (v6 left 771 orphan vertices);
- MISC demotion is skipped when the entity is used by more than one other triple;
- entity names are matched against every mention, not just the first;
- duplicate edges are merged in code only (v6's LLM `remove_labels` step never removed anything);
- new triples no longer have to carry a qualifier, so qualifiers are not invented to satisfy the rule;
- each document records the pipeline version and model under `meta`;
- **Re-DocRED gold triples are merged in.** v2–v4 re-extracted each document from scratch rather than annotating the existing labels, so v6 kept only about 10% of the Re-DocRED triples for its documents (and 82% of v6 triples are not in Re-DocRED). v7 merges every Re-DocRED triple (`Dataset/Re-DocRED/train_revised.json`, MIT) into the document before the LLM calls. Each label has `source`: `gold` (Re-DocRED only), `llm` (LLM only) or `both`. Gold triples keep their P-ID, are never deleted by MISC demotion, and a gold entity is never merged away. A third call (qualifier fill) lists every triple still without qualifiers, mostly gold ones, and adds 5W1H context where the text gives it (in the first 20-document sample, Call 2 alone added qualifiers to none of the 456 gold-only triples).

v7.1 (after a review of the 20-document Qwen sample):

- gold entities are aligned to LLM vertices only by an identical mention span or identical normalised name; partial overlaps had turned "Abraham Lincoln" into "last Abraham Lincoln and Stephen Douglas debate" and "Virginia" into "3rd Virginia Secretary of Agriculture and Forestry";
- LLM triples are cleaned before the calls: P-IDs outside the menu are dropped (P3608 "regulated by", 142 edges in v4_clean, is not a valid use of that property and was removed from the menu), and 2,183 edges whose entity types show reversed direction are swapped (e.g. person → founded by → organisation); the relation menu now shows the direction of common asymmetric relations;
- Call 3 uses invented examples (the earlier ones came from the sample documents) and a negative example of a date belonging to a different event;
- each document's `meta` records pipeline version, model, input file and thinking settings; resuming refuses to append to an output file made by another version, model or input order, or with a broken last line; a failed call is retried on its own instead of restarting the document.

v7.2: Call 3 no longer adds qualifiers to static geographic and category relations (P17, P131, P150, P27, P361, …). In the v7.1 sample 37 of 86 gold triples with qualifiers were of this kind, and most of those qualifiers were the time of another event (e.g. the year a person moved to a town attached to "town located in province").

With gold triples merged in, the plain-triple baseline for the GraphRAG comparison should be the same v7 graph with qualifiers removed, so that qualifiers are the only difference.

### Dataset versions

Only the `train` split has been processed (Re-DocRED train has ~3,000 documents).

Current versions are in `Dataset/HypeRelDocRED/train/`; superseded ones are in `archive/data/`.

| File | Location | Documents | Triples | Qualifiers | Notes |
|---|---|---:|---:|---:|---|
| `train_enriched_v2.jsonl` | archive | 743 | 8,965 | 6,086 | early qualifier set |
| `train_enriched_v3.jsonl` | archive | 584 | 6,362 | 4,383 | early qualifier set |
| `train_enriched_v4.jsonl` | current | 2,970 | 41,488 | 42,270 | 5W1H; used for the LLM-judge evaluations below |
| `train_enriched_v4_clean.jsonl` | current | 2,970 | 41,465 | 38,793 | v4 after cleaning; input to v6 |
| `train_enriched_v5.jsonl` | archive | 1,080 | 14,386 | 12,827 | correction pass (partial) |
| `train_enriched_v5_clean.jsonl` | archive | 1,053 | 14,017 | 12,483 | v5 after `postProcess.py` |
| `train_enriched_v6.jsonl` | current | 1,512 | 23,399 | 22,997 | recall + correction passes; partial, replaced by v7 |
| `train_enriched_v7.jsonl` | current | 2,970 | 123,610 | 65,931 | v7.2; all Re-DocRED triples merged in |

## Preliminary evaluation (spring 2026)

Per-run spreadsheets from this phase are in `archive/results/`.

### Knowledge graphs

Both datasets were loaded into Neo4j as separate databases — `original` (plain Re-DocRED triples) and `hyper` (HypeRelDocRED, qualifiers stored on edges) — using `src/KGConstruction/`. `src/buildKG/` renders single documents as interactive HTML graphs (vis.js); examples are in `results/graphs/`.

### GraphRAG QA pipeline (`src/evalDataset/graphRAG.py`)

1. Sample documents and have the LLM write three question types: **Simple**, **Multi-hop**, and **Qualifier** (needs time / place / reason context).
2. Extract entities from each question and retrieve a subgraph from each database with Cypher.
3. Answer each question from each subgraph.
4. An LLM judge scores both answers (0–10) and picks a winner.

### Results

**Dataset quality** (`src/evalDataset/evaluate_dataset.py`) — the LLM judge scored the Re-DocRED, v2 and v4 graphs of the same 45 documents against the source text (0–100, higher is better).

| Criterion | Re-DocRED | v2 | v4 |
|---|---:|---:|---:|
| Hallucination (higher = fewer) | 50.7 | 88.2 | 95.6 |
| Comprehensiveness | 35.4 | 73.7 | 93.5 |
| Schema mapping | 50.2 | 79.8 | 95.4 |
| Salience | 45.1 | 84.7 | 97.2 |
| Entity clarity | 67.7 | 91.1 | 96.2 |

**GraphRAG QA** — 12 runs × 9 questions = 108 questions (0–10).

| Question type | n | Original avg | Hyper avg | Hyper wins | Original wins | Ties |
|---|---:|---:|---:|---:|---:|---:|
| Simple | 36 | 2.99 | 6.43 | 20 | 6 | 10 |
| Multi-hop | 36 | 1.12 | 3.78 | 14 | 2 | 20 |
| Qualifier | 36 | 0.75 | 3.81 | 13 | 2 | 21 |
| **Total** | **108** | **1.62** | **4.67** | **47** | **10** | **51** |

The 12 runs span several iterations of the retrieval code; on the final pipeline alone (4 runs, 36 questions) the result was 13 Hyper wins, 3 Original wins and 20 ties.

**v6 check** — on a 27-question test after the v6 second pass:

- Setting aside retrieval failures, no question failed because the needed relation was missing from the graph.
- For Qualifier and Multi-hop questions, the share of questions where the answer was found rose from roughly **20% to 70%**.

Example questions from this test: *"What was the worldwide sales figure for Maeve Binchy's novels, which were translated into 37 languages?"* (more than 40 million copies) and *"In which country is the last team Henrik Malmström played for located?"* (Norway). In the judged runs, the original graph often returned nothing relevant, while the hyper-relational graph supplied the detail the question hinged on — for example, that a player's time at a club was a brief spell in 2007.

## Lessons learned

- **Extract relations in two passes.** One pass for the important relations and one for all relations, then merge, works better than asking for everything at once.
- **Do entity unification as post-processing.** It needs the whole document's graph in view; string or embedding similarity alone is too weak. Explicit rules would help (e.g. keep the longest official name for organisations).
- **Split the work into small, focused LLM calls.** Long prompts that asked for too much at once led to ignored instructions and hallucinations — made worse by working within free-tier API limits.
- **A strict schema matters.** Fixed P-IDs, 5W1H qualifier types and length-limited values made the output much easier to validate and clean.
- **Retrieval was the bottleneck.** Most remaining failures came from Cypher retrieval missing data that exists, often because an entity's name was changed during unification (abbreviations, dropped middle names).

## Limitations of the spring 2026 evaluation

- **The dataset was incomplete.** Only part of the train split had the latest pipeline applied, and the enrichment was LLM-generated with no systematic human validation.
- **LLM-as-judge bias.** The same model family generated the enrichment, the questions and the judgements. In the dataset-quality evaluation the judge also saw which graph was the newest version.
- **Small sample.** 45 documents and 108 + 27 questions, with questions generated from the hyper-relational graph itself.
- **Low absolute scores and many ties.** Both systems often failed, which points at retrieval as much as at graph content.
- **No standard baselines** such as text-chunk RAG or existing GraphRAG frameworks.
