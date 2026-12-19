"""Merge two candidate sets into QA/data/qa_candidates.jsonl.

Used on 2026-12-19 to combine
  A: 200 questions on 53 documents written by OpenAI Codex (incl. a revision of
     the 10-document Claude pilot): strong on S2 / C3 and on wording;
  B: 262 questions on 90 documents written by Claude: strong on C1 and on
     spreading questions over more documents.

Rules:
- For a document in both sets, A's question wins over a near-duplicate in B
  (A revised B's pilot); B's other questions on that document are kept.
- HOW / WHY questions with free-text answers ("slow motion", "lack of funding")
  are dropped: no triple or qualifier can hold them, so they do not test what
  the study measures.
- Questions listed in DROP are removed (negative or convoluted questions).
- At most --per-doc questions per document, chosen by type priority
  C1 > C3 > S2 > C2 > S1, so no document dominates the set.
"""
import argparse
import difflib
import json
from collections import Counter

PRIORITY = {"C1": 0, "C3": 1, "S2": 2, "C2": 3, "S1": 4}

# (title, question) pairs removed after manual review
DROP = {
    ("Eddie Robinson (baseball)",
     "Which American League team of Eddie Robinson's playing era never had him on its roster?"),
    ("March for Women's Lives",
     "Which agency stopped issuing official attendance estimates after the controversy surrounding the march "
     "compared with the 2004 March for Women's Lives?"),
}
# extra aliases for answers copied awkwardly from the text
ALIASES = {"1957 a 1964": ["1957 to 1964", "1957-1964"]}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def similar(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.75


def free_text_how_why(q: dict) -> bool:
    return (q.get("condition") or "").split(":")[0].strip().upper() in ("HOW", "WHY")


def main(args):
    a_docs, b_docs = load(args.a), load(args.b)
    b_by_title = {d["title"]: d for d in b_docs}
    stats = Counter()
    out = []
    a_titles = {d["title"] for d in a_docs}
    docs = [(d, args.a_name) for d in a_docs] + [(d, args.b_name) for d in b_docs if d["title"] not in a_titles]
    for d, src in docs:
        title = d["title"]
        qs = [dict(q, source=src) for q in d["questions"]]
        if src == args.a_name and title in b_by_title:  # add B's questions that A does not already cover
            for q in b_by_title[title]["questions"]:
                if any(similar(q["question"], x["question"]) for x in qs):
                    stats["b_duplicate_of_a"] += 1
                else:
                    qs.append(dict(q, source=args.b_name))
        kept = []
        for q in qs:
            if (title, q["question"]) in DROP:
                stats["dropped_manual"] += 1
            elif free_text_how_why(q):
                stats["dropped_how_why"] += 1
            else:
                if q["answer"] in ALIASES:
                    q["answer_aliases"] = sorted(set(q.get("answer_aliases", [])) | set(ALIASES[q["answer"]]))
                kept.append(q)
        kept.sort(key=lambda q: PRIORITY[q["type"]])  # stable: keeps the writer's order within a type
        stats["over_per_doc_cap"] += max(0, len(kept) - args.per_doc)
        kept = kept[:args.per_doc]
        if kept:
            out.append({"title": title, "cond_doc": d.get("cond_doc"),
                        "model": "merged: " + ", ".join(sorted({q["source"] for q in kept})),
                        "questions": kept})

    with open(args.output, "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    qs = [q for d in out for q in d["questions"]]
    print(f"✅ {len(out)}개 문서, {len(qs)}개 질문 → {args.output}")
    print(f"   유형: {dict(Counter(q['type'] for q in qs))}")
    print(f"   출처: {dict(Counter(q['source'] for q in qs))}")
    print(f"   제외: {dict(stats)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Merge two QA candidate files")
    p.add_argument("--a", required=True, help="preferred set (wins on near-duplicates)")
    p.add_argument("--b", required=True)
    p.add_argument("--a-name", default="codex")
    p.add_argument("--b-name", default="claude")
    p.add_argument("--per-doc", type=int, default=3)
    p.add_argument("--output", default="./QA/data/qa_candidates.jsonl")
    main(p.parse_args())
