"""Step 5: retrieve and answer every QA question with each system.

Systems (only the retrieval units differ; retriever, budget, reader and prompt are shared):
  text    3-sentence windows of the document text
  triple  v7 triples as "head | relation | tail" (qualifiers removed)
  hyper   the same v7 triples with their qualifiers appended
  oracle  the question's evidence sentences (upper bound for the reader)
  redocred  only the original Re-DocRED triples, without the added triples or qualifiers
  shuffled  the hyper contexts of --shuffle-from, with the qualifiers of each document
            attached to the wrong facts (same facts, same words, wrong links)
  closed  no context at all (what the reader already knows; only useful with --reader-prompt guess)

Retrieval: every unit gets a dense (or BM25) similarity score to the question,
plus a fixed bonus when it mentions an entity named in the question. Units are
taken by score until the context budget (in words) is full. Each unit starts
with its document title, for every system alike.

The corpus is the QA documents plus the distractor documents from split.json.
--reader-prompt guess asks for a best guess instead of allowing "unknown", to
check how much of a system's error is the reader abstaining. --context-from
answers with exactly the contexts of an earlier run, so only the prompt differs
(and no retrieval index has to be built).

Reader calls go to LLM_MODEL (Qwen) one at a time. Answers are appended to
results/eval/answers.jsonl, so a stopped run continues where it left off.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter

from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Dataset"))
from enrich_v7 import RELATION_MAP  # noqa: E402
from llm_backend import last_call_info, llm_call  # noqa: E402

SYSTEMS = ["text", "triple", "hyper", "oracle"]  # default run; "closed" only on request


class Answer(BaseModel):
    answer: str = Field(description="Short answer, or 'unknown' if the context does not contain it")


class Guess(BaseModel):
    answer: str = Field(description="Short answer; the most likely one if the context does not settle it")


READER_PROMPT = """Answer the question using only the context below. Give a short answer
(a name, date, place or short phrase), not a sentence. If the context does not
contain the answer, answer "unknown".

[Context]
{context}

[Question]
{question}
"""

GUESS_PROMPT = """Answer the question using the context below. Give a short answer
(a name, date, place or short phrase), not a sentence. If the context does not
settle the answer, give the single most likely answer. Always give an answer;
never answer "unknown".

[Context]
{context}

[Question]
{question}
"""

READERS = {"abstain": (READER_PROMPT, Answer), "guess": (GUESS_PROMPT, Guess)}


# ── Retrieval units ─────────────────────────────────────────────────────────

def text_units(doc: dict, window: int = 3, stride: int = 2) -> list[str]:
    sents = [" ".join(s) for s in doc["sents"]]
    starts = range(0, max(len(sents) - window, 0) + 1, stride)
    units = [" ".join(sents[i:i + window]) for i in starts]
    if len(sents) > window and (len(sents) - window) % stride:
        units.append(" ".join(sents[-window:]))
    return units


def entity_name(mentions: list, with_aliases: bool, max_aliases: int = 3) -> str:
    """First mention's name, plus up to max_aliases other distinct mention names in brackets."""
    name = mentions[0]["name"]
    if not with_aliases:
        return name
    seen, aliases = {name.lower()}, []
    for m in mentions[1:]:
        if m["name"].lower() not in seen:
            seen.add(m["name"].lower())
            aliases.append(m["name"])
    return name + (f" ({'; '.join(aliases[:max_aliases])})" if aliases else "")


def fact_parts(doc: dict, lbl: dict, with_aliases: bool) -> tuple[str, str]:
    """One edge as ("head | relation | tail", " | WHEN: ... | WHERE: ...")."""
    vs = doc["vertexSet"]
    head, tail = entity_name(vs[lbl["h"]], with_aliases), entity_name(vs[lbl["t"]], with_aliases)
    return (f"{head} | {RELATION_MAP.get(lbl['r'], lbl['r'])} | {tail}",
            "".join(f" | {q['qualifier']}: {q['qualifier_value']}" for q in lbl.get("qualifiers", [])))


def fact_units(doc: dict, with_qualifiers: bool, with_aliases: bool = False, gold_only: bool = False) -> list[str]:
    seen, units = set(), []
    for lbl in doc["labels"]:
        if gold_only and lbl.get("source") not in ("gold", "both"):
            continue
        base, quals = fact_parts(doc, lbl, with_aliases)
        unit = base + (quals if with_qualifiers else "")
        if unit not in seen:  # without qualifiers, edges that differed only by qualifier collapse
            seen.add(unit)
            units.append(unit)
    return units


def build_units(docs: dict, with_aliases: bool = False) -> dict:
    out = {s: [] for s in ("text", "triple", "hyper", "redocred")}
    for title, doc in docs.items():
        for s, units in (("text", text_units(doc)), ("triple", fact_units(doc, False, with_aliases)),
                         ("hyper", fact_units(doc, True, with_aliases)),
                         ("redocred", fact_units(doc, False, with_aliases, gold_only=True))):
            out[s] += [{"title": title, "text": f"[{title}] {u}"} for u in units]
    return out


def shuffle_qualifiers(context: list[str], docs: dict, with_aliases: bool, seed: str) -> list[str]:
    """The same retrieved facts, with the qualifiers of each document moved to another of its facts."""
    parts = {}
    for title in {c[1:].split("] ", 1)[0] for c in context}:
        for lbl in docs[title]["labels"]:
            base, quals = fact_parts(docs[title], lbl, with_aliases)
            parts[f"[{title}] {base}{quals}"] = (title, f"[{title}] {base}", quals)
    missing = [c for c in context if c not in parts]
    if missing:
        raise SystemExit(f"🛑 v7 파일에서 찾을 수 없는 사실이 컨텍스트에 있습니다: {missing[:2]}")
    out, rng = list(context), random.Random(seed)
    for title in sorted({parts[c][0] for c in context}):
        idx = [i for i, c in enumerate(context) if parts[c][0] == title and parts[c][2]]
        rng.shuffle(idx)
        for i, j in zip(idx, idx[1:] + idx[:1]):  # each fact takes the qualifiers of the next one
            out[i] = parts[context[i]][1] + parts[context[j]][2]
    return out


# ── Scoring ──────────────────────────────────────────────────────────────────

def tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-z]+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = set(tokens(query))
        out = []
        for d, ln in zip(self.docs, self.len):
            s = 0.0
            for w in q:
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        top = max(out) if out else 0
        return [x / top if top else 0.0 for x in out]  # scale to 0..1 like cosine


class Dense:
    def __init__(self, texts: list[str], model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

    def scores(self, query: str) -> list[float]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return (self.emb @ q).tolist()


def question_entities(question: str, names: set) -> set:
    q = " " + " ".join(tokens(question)) + " "
    return {n for n in names if len(n) >= 4 and f" {n} " in q}


def retrieve(question: str, units: list[dict], scores: list[float], q_entities: set,
             budget: int, bonus: float) -> list[str]:
    ranked = []
    for u, s in zip(units, scores):
        norm = " " + " ".join(tokens(u["text"])) + " "
        if any(f" {e} " in norm for e in q_entities):
            s += bonus
        ranked.append((s, u["text"]))
    ranked.sort(key=lambda x: -x[0])
    out, used = [], 0
    for _, text in ranked:
        n = len(text.split())
        if used + n > budget:
            continue  # too long for what is left; a shorter unit may still fit
        out.append(text)
        used += n
    return out


# ── Main ─────────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(args):
    questions = load_jsonl(args.qa)
    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)
    corpus_titles = set(split["qa_docs"]) | set(split["distractor_docs"])
    docs = {}
    with open(args.v7, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if args.corpus == "all" or d["title"] in corpus_titles:
                docs[d["title"]] = d
    missing = {q["title"] for q in questions} - set(docs)
    if missing:
        raise SystemExit(f"🛑 v7 파일에 없는 QA 문서가 있습니다: {sorted(missing)[:5]}")

    systems = [s for s in args.systems.split(",") if s]
    fixed = {}
    if args.context_from:
        fixed = {(r["qid"], r["system"]): r for r in load_jsonl(args.context_from)}
        lost = [(q["qid"], s) for q in questions for s in systems
                if s not in ("oracle", "closed", "shuffled") and (q["qid"], s) not in fixed]
        if lost:
            raise SystemExit(f"🛑 {args.context_from} 에 컨텍스트가 없는 항목이 있습니다: {lost[:5]}")
    hyper_contexts = {}
    if "shuffled" in systems and not all((q["qid"], "shuffled") in fixed for q in questions):
        if not args.shuffle_from:
            raise SystemExit("🛑 shuffled 는 --shuffle-from (hyper 답변이 있는 answers.jsonl) 이 필요합니다")
        hyper_contexts = {r["qid"]: r["context"] for r in load_jsonl(args.shuffle_from) if r["system"] == "hyper"}
    units = {} if fixed else build_units(docs, args.aliases)
    if fixed:
        print(f"📚 {args.context_from} 의 컨텍스트를 그대로 사용 | 리더 프롬프트 {args.reader_prompt}")
    else:
        print(f"📚 코퍼스 문서 {len(docs)}개 ({args.corpus}) | 검색 단위: " +
              ", ".join(f"{s} {len(units[s])}" for s in units) +
              f" | 검색기 {args.retriever} | 별칭 {'on' if args.aliases else 'off'}")
    names = {" ".join(tokens(m["name"])) for d in docs.values() for ent in d["vertexSet"] for m in ent}

    scorers = {}
    for s in systems:
        if s in ("oracle", "closed", "shuffled") or fixed:
            continue
        texts = [u["text"] for u in units[s]]
        scorers[s] = Dense(texts, args.embed_model) if args.retriever == "dense" else BM25(texts)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    done = set()
    if os.path.exists(args.output):
        done = {(r["qid"], r["system"]) for r in load_jsonl(args.output)}
    reuse = [s for s in args.reuse_systems.split(",") if s]
    if args.reuse_from and reuse:
        copied = [r for r in load_jsonl(args.reuse_from)
                  if r["system"] in reuse and (r["qid"], r["system"]) not in done]
        with open(args.output, "a", encoding="utf-8") as f:
            for r in copied:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done |= {(r["qid"], r["system"]) for r in copied}
        print(f"♻️ {args.reuse_from} 에서 {', '.join(reuse)} 답변 {len(copied)}개를 그대로 가져왔습니다")
    todo = [(q, s) for q in questions for s in systems if (q["qid"], s) not in done]
    print(f"🚀 리더 {os.getenv('LLM_MODEL')} | 질문 {len(questions)} × 시스템 {len(systems)} | 남은 호출 {len(todo)}")

    t_run = time.time()
    for k, (q, s) in enumerate(todo, 1):
        if s == "oracle":
            context = [f"[{q['title']}] {line.split('] ', 1)[-1]}" for line in q["evidence"].split("\n") if line]
        elif s == "closed":
            context = []
        elif (q["qid"], s) in fixed:
            context = fixed[(q["qid"], s)]["context"]
        elif s == "shuffled":
            context = shuffle_qualifiers(hyper_contexts[q["qid"]], docs, args.aliases, q["qid"])
        else:
            context = retrieve(q["question"], units[s], scorers[s].scores(q["question"]),
                               question_entities(q["question"], names), args.budget, args.entity_bonus)
        template, schema = READERS[args.reader_prompt]
        prompt = template.format(context="\n".join(f"- {c}" for c in context) or "(none)", question=q["question"])
        result = None
        for attempt in range(1, 4):
            result = llm_call(prompt, schema)
            if result is not None:
                break
            time.sleep(10)
        if result is None:
            raise SystemExit(f"🛑 {q['qid']} / {s} 에서 3번 연속 실패. 다시 실행하면 이어서 진행됩니다.")
        rec = {"qid": q["qid"], "system": s, "prediction": result.answer, "context": context,
               "retriever": args.retriever, "budget": args.budget, "reader": os.getenv("LLM_MODEL"),
               "corpus": args.corpus, "aliases": args.aliases, "reader_prompt": args.reader_prompt}
        if fixed and (q["qid"], s) in fixed:  # settings of the run the context came from
            rec.update({k: fixed[(q["qid"], s)][k] for k in ("retriever", "budget", "corpus", "aliases")
                        if k in fixed[(q["qid"], s)]})
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        avg = (time.time() - t_run) / k
        print(f"[{k}/{len(todo)}] {q['qid']} {s:6s} → {result.answer[:40]!r} ({last_call_info()}) "
              f"⏳ 남은 시간 약 {avg * (len(todo) - k) / 60:.0f}분")
    print(f"\n✅ 완료 → {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Retrieve + answer with text / triple / hyper / oracle")
    p.add_argument("--qa", default="./QA/data/qa_v1.jsonl")
    p.add_argument("--split", default="./QA/data/split.json")
    p.add_argument("--v7", default="./Dataset/HypeRelDocRED/train/train_enriched_v7.jsonl")
    p.add_argument("--output", default="./results/eval/answers.jsonl")
    p.add_argument("--systems", default=",".join(SYSTEMS))
    p.add_argument("--retriever", choices=["dense", "bm25"], default="dense")
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--budget", type=int, default=600, help="context budget in words (about 800 tokens)")
    p.add_argument("--entity-bonus", type=float, default=0.1)
    p.add_argument("--corpus", choices=["split", "all"], default="split",
                   help="split: QA docs + 300 distractors; all: every v7 document")
    p.add_argument("--aliases", action="store_true",
                   help="write other mention names of each entity next to its name in fact units")
    p.add_argument("--reuse-from", default="", help="answers.jsonl of an earlier run to copy answers from")
    p.add_argument("--reuse-systems", default="", help="systems whose answers are copied, e.g. text,oracle")
    p.add_argument("--reader-prompt", choices=sorted(READERS), default="abstain",
                   help='abstain: "unknown" is allowed; guess: always give the most likely answer')
    p.add_argument("--context-from", default="", help="answers.jsonl of an earlier run whose contexts are used as they are")
    p.add_argument("--shuffle-from", default="", help="answers.jsonl whose hyper contexts are used for the shuffled system")
    main(p.parse_args())
