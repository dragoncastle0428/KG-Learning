"""Step 1: choose the QA documents and the distractor documents.

Only documents already in the v7 output are used, so the graph exists for every
question. The choice looks at the Re-DocRED text annotation only (how many TIME
entities a document has), never at v7 triples or qualifiers, so the QA set stays
independent of the hyper-relational graph.

Output (default QA/data/split.json):
  qa_docs          documents questions are generated from
    cond_docs      the part picked for having many dates (for condition questions)
  distractor_docs  extra documents added to the retrieval corpus
  qual_docs        every other v7 document; the qualifier-precision sample comes from these
"""
import argparse
import json
import os
import random


def load_v7_titles(path: str) -> list[str]:
    titles = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                titles.append(json.loads(line)["title"])
            except (json.JSONDecodeError, KeyError):
                continue  # a half-written last line while the run is still going
    return titles


def n_time_entities(doc: dict) -> int:
    return sum(1 for ent in doc["vertexSet"] if ent[0]["type"] == "TIME")


def main(args):
    titles = load_v7_titles(args.v7)
    with open(args.gold, encoding="utf-8") as f:
        gold = {d["title"]: d for d in json.load(f)}
    titles = [t for t in titles if t in gold]
    need = args.n_qa + args.n_distractors
    if len(titles) < need:
        raise SystemExit(f"🛑 v7 문서가 {len(titles)}개뿐입니다. 최소 {need}개가 필요해요. 추출이 더 진행된 뒤 다시 실행하세요.")

    rng = random.Random(args.seed)
    rich = [t for t in titles if n_time_entities(gold[t]) >= args.min_time]
    if args.qa_from:
        # QA documents are fixed by an existing candidates file (questions already written)
        with open(args.qa_from, encoding="utf-8") as f:
            qa = [json.loads(line)["title"] for line in f if line.strip()]
        missing = [t for t in qa if t not in set(titles)]
        if missing:
            raise SystemExit(f"🛑 v7에 없는 QA 문서: {missing[:5]}")
        rich_set = set(rich)
        cond = [t for t in qa if t in rich_set]
        qa_set = set(qa)
        rest = [t for t in titles if t not in qa_set]
        rng.shuffle(rest)
        plain = [t for t in qa if t not in rich_set]
        distractors = rest[:args.n_distractors]
    else:
        rng.shuffle(rich)
        cond = rich[:args.n_cond]
        cond_set = set(cond)
        rest = [t for t in titles if t not in cond_set]
        rng.shuffle(rest)
        plain = rest[:args.n_qa - len(cond)]
        qa = cond + plain
        distractors = rest[len(plain):len(plain) + args.n_distractors]
    qa_set = set(qa)
    qual = [t for t in titles if t not in qa_set]

    split = {
        "meta": {"v7": os.path.basename(args.v7), "v7_docs": len(titles), "seed": args.seed,
                 "min_time": args.min_time, "rich_docs": len(rich), "qa_from": args.qa_from},
        "qa_docs": qa,
        "cond_docs": cond,
        "distractor_docs": distractors,
        "qual_docs": qual,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=1)
    print(f"✅ v7 문서 {len(titles)}개 중 날짜가 {args.min_time}개 이상인 문서 {len(rich)}개")
    print(f"   QA 문서 {len(qa)}개 (조건 질문용 {len(cond)} + 무작위 {len(plain)}) | "
          f"방해 문서 {len(distractors)}개 | qualifier 표본용 문서 {len(qual)}개")
    print(f"   → {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Pick QA and distractor documents from the v7 output")
    p.add_argument("--v7", default="./Dataset/HypeRelDocRED/train/train_enriched_v7.jsonl")
    p.add_argument("--gold", default="./Dataset/Re-DocRED/train_revised.json")
    p.add_argument("--output", default="./QA/data/split.json")
    p.add_argument("--n-qa", type=int, default=200)
    p.add_argument("--n-cond", type=int, default=130, help="QA documents picked for having many dates")
    p.add_argument("--min-time", type=int, default=3, help="TIME entities needed to count as date-rich")
    p.add_argument("--n-distractors", type=int, default=300)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--qa-from", default=None,
                   help="use the documents of this candidates file as QA documents (only distractors are sampled)")
    main(p.parse_args())
