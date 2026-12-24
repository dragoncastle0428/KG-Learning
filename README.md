R# HypeRelDocRED: Do Qualifiers Help GraphRAG?

Knowledge graphs for RAG usually store facts as triples `(head, relation, tail)` and lose *when*, *where* or *in what role* a fact holds. This project adds that context back as typed **qualifiers** and measures how much they help question answering when everything else stays the same.

It contains:

- **HypeRelDocRED**: the 2,970 training documents of [Re-DocRED](https://github.com/tonytan48/Re-DocRED) with 123,610 triples and 65,931 qualifiers
- **196 questions** written from the document text, not from the graph
- a **controlled comparison** of plain triples, triples with qualifiers, and text RAG

## Example

*On what date was James Fenimore Cooper's novel The Red Rover published in London?*

| Graph | Retrieved facts | Answer |
|---|---|---|
| Triples | publication date: Jan 9, 1828 / Nov 27, 1827 / Nov 30, 1827 | November 27, 1827 ❌ |
| Triples + qualifiers | Nov 30, 1827 (`WHERE: London`) / Nov 27, 1827 (`WHERE: Paris`) / Jan 9, 1828 (`WHERE: United States`) | November 30, 1827 ✅ |

## Results

All systems use the same retriever (bge-small-en-v1.5 plus a small bonus for entities in the question), 600-word context budget and reader (Qwen3.5-397B). They search all 2,970 documents. **Triple** is the **Hyper** graph with its qualifiers removed, so qualifiers are the only difference between the two.

| F1 | All (196) | Conditional (116) | Simple (80) | Judge accuracy |
|---|---:|---:|---:|---:|
| Triple | .543 | .433 | .702 | .536 |
| Hyper (triples + qualifiers) | **.884** | **.881** | **.888** | **.903** |
| Text RAG | .967 | .968 | .965 | .990 |
| Oracle (evidence sentences) | .973 | .961 | .990 | .995 |

- **Qualifiers raise F1 by .34** (95% CI .27–.41).
- **Text RAG is still better.** The questions come from single passages, which suits text retrieval.

The reader may answer "unknown", and most Triple errors (79 of 91) are exactly that. With a prompt that asks for a best guess, on the same contexts:

| F1, best guess | All (196) | Conditional (116) | Simple (80) | Judge accuracy |
|---|---:|---:|---:|---:|
| No context | .452 | .448 | .459 | .429 |
| Triple | .733 | .649 | .856 | .730 |
| Hyper (triples + qualifiers) | **.954** | **.938** | **.977** | **.969** |
| Text RAG | .981 | .982 | .980 | .995 |

- **The gain is smaller but remains**: +.22 F1 (95% CI .16–.28). About a third of the original gap was the reader declining to answer.
- **The reader knows some answers from memory.** On the 112 questions it gets wrong without context, the gap is +.27.

Conditional questions need a time, place or role to be answered, or ask for one; simple questions do not. A smaller 432-document corpus, with and without entity aliases, gives a gap of +.33. Raw answers, judgements and scores are in `results/`.

## Dataset

`Dataset/HypeRelDocRED/train/train_enriched_v7.jsonl` keeps the Re-DocRED JSONL format and adds two fields to each label:

```json
{"h": 1, "r": "P1366", "t": 2, "evidence": [0],
 "qualifiers": [{"qualifier": "HOW", "qualifier_value": "rebranded"}],
 "source": "llm"}
```

- **Relations** are Wikidata properties from a fixed menu of 105.
- **Qualifier types** are `WHEN`, `WHERE`, `WHO`, `WHAT`, `WHY` and `HOW`; values have at most seven words.
- **`source`** is `gold` (only in Re-DocRED), `llm` (only from the LLMs) or `both`.

| | Count |
|---|---:|
| Triples: Re-DocRED only / LLM only / both | 74,547 / 40,148 / 8,915 |
| Triples with at least one qualifier | 49,135 (40%) |
| `WHAT` / `WHEN` / `WHERE` | 23,207 / 16,722 / 11,701 |
| `HOW` / `WHY` / `WHO` | 7,569 / 3,775 / 2,957 |

**How it was built.** Candidate triples and qualifiers from Gemini 2.5 Flash are merged with every Re-DocRED triple. Qwen3.5-397B then makes three passes per document: add missing relations, correct errors, and add qualifiers to triples that have none. Re-DocRED triples are never edited, only given qualifiers. The full story from v2 to v7 is in [docs/history.md](docs/history.md).

**Quality.** The graph is LLM-generated and noisy. In a hand-checked random sample of 50 qualified facts, 41 triples were correct (.82, 95% CI .69–.90), and 28 of the 41 qualifiers on those triples (.68, CI .53–.80). `WHAT` is the weakest type (5 of 12).

## Questions

`QA/data/qa_v1.jsonl` has 196 questions from 85 documents, written by Claude (105) and GPT (91) from the document text only.

| Type | n | What it needs |
|---|---:|---|
| C1 | 60 | a condition to choose between several answers |
| C2 | 40 | the condition itself is the answer |
| C3 | 16 | a condition and a second hop |
| S1 | 50 | one fact |
| S2 | 30 | two facts |

The candidates were filtered with labels made by LLMs (`QA/review/`). A random 50 of the final questions were then checked by hand: all 50 answers were correct and 49 questions were clear.

The LLM judge is Mistral-Small-4, a different model family from the reader and the question writers. It agreed with hand labels on 49 of 50 answers. (The hand labels are in `results/eval_full/judge_check - 복사본.xlsx`; the labels in `judge_check.xlsx` next to it were filled in by an LLM.)

## Limitations

- Questions come from single documents, so nothing here tests questions that span documents.
- One reader, one retriever, and flat retrieval of facts without graph traversal. Published systems such as [HyperGraphRAG](https://github.com/LHRLAB/HyperGraphRAG) were not run.
- The same model (Qwen) helped build the graph and answers the questions.
- Hand checks were done by one person on samples of 50.

## Running it

Python 3.10+:

```bash
pip install openai google-genai pydantic python-dotenv openpyxl sentence-transformers
```

Create a git-ignored `.env`. Any OpenAI-compatible endpoint works:

```
LLM_BACKEND=openai
OPENAI_BASE_URL=...
OPENAI_API_KEY=...
LLM_MODEL=Qwen/Qwen3.5-397B-A17B-FP8              # extraction and reader
LLM_THINKING=0
JUDGE_MODEL=mistralai/Mistral-Small-4-119B-2603   # judge
```

Every step is a VS Code launch configuration (Run and Debug, `.vscode/launch.json`). Interrupted runs continue where they stopped.

| Configuration | What it does |
|---|---|
| `0` | test the connection to the endpoint |
| `1`, `3` | build v7 for 20 sample documents, or for the whole train split |
| `QA-1` to `QA-5` | select documents, generate and review questions |
| `E-1b`, `E-2b`, `E-3b` | answer, judge and score: main results |
| `E-1c`, `E-2c`, `E-3c` | the same with the best-guess prompt, on the contexts of `E-1b` |
| `E-1`, `E-2`, `E-3` and `E-1a`, `E-2a`, `E-3a` | 432-document corpus, without and with aliases |

`E-1b` reuses the oracle answers of `E-1`, so run `E-1` and `E-2` first when starting from nothing. To recompute the main scores from the stored answers, without any model call:

```bash
python QA/score.py --answers results/eval_full/answers.jsonl \
    --judgements results/eval_full/judgements.jsonl --output results/eval_full/scores.json \
    --judge-check results/eval_full/judge_check.xlsx
```

## Repository structure

```
Dataset/
  HypeRelDocRED/train/   v7 (current), earlier v4 and v6, in Re-DocRED JSONL format + qualifiers
  Re-DocRED/             Re-DocRED train split (MIT)
  enrich_v7.py           build v7
  llm_backend.py         LLM calls: Gemini or any OpenAI-compatible endpoint
  compare_versions.py    compare two dataset files document by document
QA/
  data/qa_v1.jsonl       the 196 questions
  review/                review spreadsheets, filled by LLMs
  select_docs.py, generate_qa.py, merge_candidates.py, build_review.py, finalize_review.py
  eval_rag.py            retrieve + answer: text, triple, hyper, oracle, closed (no context)
  judge.py, score.py     LLM judge; EM, F1, retrieval recall, McNemar and bootstrap tests
results/
  eval/, eval_alias/     432-document corpus, without and with aliases
  eval_full/             main results: 2,970 documents, aliases
  eval_guess/            best-guess prompt
  graphs/                example graph visualisations (open in a browser)
docs/history.md          dataset versions v2 to v7 and the spring 2026 evaluation
src/, archive/, lib/     Neo4j and visualisation code, data and results from spring 2026
```

## Data sources and licence

- **Re-DocRED**: Tan et al., *Revisiting DocRED: Addressing the False Negative Problem in Relation Extraction*, EMNLP 2022. [GitHub](https://github.com/tonytan48/Re-DocRED), MIT licence. HypeRelDocRED is derived from it.
- Relation IDs follow [Wikidata](https://www.wikidata.org/).
