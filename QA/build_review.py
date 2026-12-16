"""Step 3: filter the QA candidates and build the two review spreadsheets.

QA/review/qa_review.xlsx
    Candidate questions that pass the automatic checks, grouped by document so
    each document is read once. Fill the yellow columns from the dropdowns.
QA/review/qualifier_review.xlsx
    A random sample of v7 qualifiers from documents that are NOT QA documents,
    half on gold-only triples and half on llm/both triples.

An existing review file is never overwritten (it may hold your labels) unless
--overwrite is given.
"""
import argparse
import difflib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Dataset"))
from enrich_v7 import RELATION_MAP  # noqa: E402

TARGETS = {"C1": 60, "C2": 40, "C3": 20, "S1": 50, "S2": 30}
QUAL_LABELS = ["correct", "wrong_value", "other_relation", "entity_description", "unsupported"]
YELLOW = PatternFill("solid", fgColor="FFF2CC")


def norm(text: str) -> str:
    """Letters and digits only, so tokenised text ("Zest Air 's") matches "Zest Air's"."""
    return re.sub(r"[^0-9a-z]", "", text.lower())


def check(q: dict, sents: list) -> str | None:
    """Reason the candidate is dropped, or None if it passes."""
    doc = norm(" ".join(" ".join(s) for s in sents))
    a = norm(q["answer"])
    if not a:
        return "empty_answer"
    if not q["evidence_sents"] or any(i < 0 or i >= len(sents) for i in q["evidence_sents"]):
        return "bad_evidence_ids"
    if a not in doc:
        return "answer_not_in_doc"
    ev = norm(" ".join(" ".join(sents[i]) for i in q["evidence_sents"]))
    if a not in ev:
        return "answer_not_in_evidence"
    if a in norm(q["question"]):
        return "answer_in_question"
    if q["type"] in ("C1", "C2", "C3") and not q.get("condition"):
        return "no_condition"
    if q["type"] == "C1":
        others = [norm(o) for o in q.get("other_answers", []) if norm(o)]
        if not others:
            return "c1_no_other_answer"
        if any(o == a or o not in doc for o in others):
            return "c1_other_answer_bad"
    return None


def style_sheet(ws, headers: list, widths: dict, review_cols: list, validations: dict):
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "B2"
    for i, h in enumerate(headers, 1):
        col = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col].width = widths.get(h, 18)
        if h in review_cols:
            ws.cell(row=1, column=i).fill = YELLOW
    for h, options in validations.items():
        col = ws.cell(row=1, column=headers.index(h) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}5000")


def build_qa_sheet(args, gold, rng) -> None:
    out = os.path.join(args.review_dir, "qa_review.xlsx")
    if os.path.exists(out) and not args.overwrite:
        print(f"⏭️ {out} 가 이미 있어서 건너뜁니다 (라벨 보호). 새로 만들려면 --overwrite")
        return
    docs = []
    with open(args.candidates, encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    dropped, kept = Counter(), []
    for d in docs:
        sents = gold[d["title"]]["sents"]
        for q in d["questions"]:
            reason = check(q, sents)
            if reason:
                dropped[reason] += 1
                continue
            if any(difflib.SequenceMatcher(None, q["question"].lower(), k["question"].lower()).ratio() >= 0.85
                   for k in kept if k["title"] == d["title"]):
                dropped["duplicate"] += 1
                continue
            kept.append(dict(q, title=d["title"]))

    # Cap each type at 1.5x its target, choosing documents in random order.
    by_doc = defaultdict(list)
    for q in kept:
        by_doc[q["title"]].append(q)
    order = list(by_doc)
    rng.shuffle(order)
    count, rows = Counter(), []
    for t in order:
        for q in by_doc[t]:
            if count[q["type"]] < TARGETS[q["type"]] * args.oversample:
                count[q["type"]] += 1
                rows.append(q)
            else:
                dropped["over_type_cap"] += 1

    review = ["answerable", "answer_ok", "fixed_answer", "condition_needed", "unambiguous", "type_ok", "note"]
    headers = ["qid", "title", "type", "question", "answer", "answer_aliases", "condition",
               "question_without_condition", "other_answers", "evidence"] + review + ["document"]
    wb = Workbook()
    ws = wb.active
    ws.title = "qa"
    style_sheet(ws, headers,
                {"qid": 8, "title": 22, "type": 6, "question": 50, "answer": 22, "evidence": 70,
                 "question_without_condition": 30, "other_answers": 22, "note": 25, "document": 60},
                review,
                {"answerable": ["yes", "no"], "answer_ok": ["ok", "fixed", "wrong"],
                 "condition_needed": ["yes", "no"], "unambiguous": ["yes", "no"],
                 "type_ok": ["ok"] + list(TARGETS)})
    for n, q in enumerate(rows, 1):
        sents = gold[q["title"]]["sents"]
        evidence = "\n".join(f"[{i}] {' '.join(sents[i])}" for i in sorted(set(q["evidence_sents"])))
        document = "\n".join(f"[{i}] {' '.join(s)}" for i, s in enumerate(sents))
        ws.append([f"q{n:04d}", q["title"], q["type"], q["question"], q["answer"],
                   " | ".join(q.get("answer_aliases", [])), q.get("condition") or "",
                   q.get("question_without_condition") or "", " | ".join(q.get("other_answers", [])),
                   evidence] + [""] * len(review) + [document])
        for c in ws[ws.max_row]:
            c.alignment = Alignment(wrap_text=c.column_letter not in ("A", "C"), vertical="top")
    os.makedirs(args.review_dir, exist_ok=True)
    wb.save(out)
    total = sum(len(d["questions"]) for d in docs)
    print(f"✅ QA 후보 {total}개 → 검토할 질문 {len(rows)}개 ({dict(count)})")
    print(f"   제외: {dict(dropped)}")
    short = {t: TARGETS[t] for t in TARGETS if count[t] < TARGETS[t]}
    if short:
        print(f"   ⚠️ 목표보다 적은 유형 (목표치): {short}. 검증에서 일부가 빠지면 더 부족해집니다.")
    print(f"   → {out}")


def build_qualifier_sheet(args, rng) -> None:
    out = os.path.join(args.review_dir, "qualifier_review.xlsx")
    if os.path.exists(out) and not args.overwrite:
        print(f"⏭️ {out} 가 이미 있어서 건너뜁니다 (라벨 보호). 새로 만들려면 --overwrite")
        return
    with open(args.split, encoding="utf-8") as f:
        qual_docs = set(json.load(f)["qual_docs"])
    pools = {"gold": [], "llm": []}
    docs = {}
    with open(args.v7, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d["title"] not in qual_docs:
                continue
            docs[d["title"]] = d
            for li, lbl in enumerate(d["labels"]):
                stratum = "gold" if lbl.get("source") == "gold" else "llm"
                for qi in range(len(lbl.get("qualifiers", []))):
                    pools[stratum].append((d["title"], li, qi))

    headers = ["sid", "title", "head", "relation", "tail", "source", "q_type", "q_value", "evidence",
               "triple_ok", "qual_label", "note", "document"]
    wb = Workbook()
    ws = wb.active
    ws.title = "qualifiers"
    style_sheet(ws, headers,
                {"sid": 8, "title": 22, "head": 22, "relation": 24, "tail": 22, "q_value": 28,
                 "evidence": 60, "qual_label": 18, "note": 25, "document": 60},
                ["triple_ok", "qual_label", "note"],
                {"triple_ok": ["yes", "no"], "qual_label": QUAL_LABELS})
    picked = []
    for stratum, pool in pools.items():
        rng.shuffle(pool)
        picked += [(stratum, x) for x in pool[:args.n_qual // 2]]
    rng.shuffle(picked)
    for n, (stratum, (title, li, qi)) in enumerate(picked, 1):
        d = docs[title]
        lbl = d["labels"][li]
        q = lbl["qualifiers"][qi]
        sents = d["sents"]
        evidence = "\n".join(f"[{i}] {' '.join(sents[i])}" for i in sorted(set(lbl.get("evidence", [])))
                             if 0 <= i < len(sents))
        document = "\n".join(f"[{i}] {' '.join(s)}" for i, s in enumerate(sents))
        ws.append([f"s{n:03d}", title, d["vertexSet"][lbl["h"]][0]["name"],
                   f"{lbl['r']} {RELATION_MAP.get(lbl['r'], '')}", d["vertexSet"][lbl["t"]][0]["name"],
                   lbl.get("source", "llm"), q["qualifier"], q["qualifier_value"], evidence,
                   "", "", "", document])
        for c in ws[ws.max_row]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    os.makedirs(args.review_dir, exist_ok=True)
    wb.save(out)
    types = Counter(ws.cell(row=r, column=7).value for r in range(2, ws.max_row + 1))
    print(f"✅ qualifier 표본 {len(picked)}개 (전체: gold {len(pools['gold'])} / llm·both {len(pools['llm'])}) "
          f"종류별 {dict(types)}")
    print(f"   → {out}")


def main(args):
    with open(args.gold, encoding="utf-8") as f:
        gold = {d["title"]: d for d in json.load(f)}
    build_qa_sheet(args, gold, random.Random(args.seed))
    build_qualifier_sheet(args, random.Random(args.seed + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Filter QA candidates and build review spreadsheets")
    p.add_argument("--candidates", default="./QA/data/qa_candidates.jsonl")
    p.add_argument("--split", default="./QA/data/split.json")
    p.add_argument("--gold", default="./Dataset/Re-DocRED/train_revised.json")
    p.add_argument("--v7", default="./Dataset/HypeRelDocRED/train/train_enriched_v7.jsonl")
    p.add_argument("--review-dir", default="./QA/review")
    p.add_argument("--oversample", type=float, default=1.5, help="review up to this many times each type's target")
    p.add_argument("--n-qual", type=int, default=200)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
