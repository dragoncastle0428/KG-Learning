"""Step 4: read the filled review spreadsheets.

QA: a question is kept when answerable=yes, answer_ok is ok or fixed,
unambiguous=yes, (for C1) condition_needed=yes, and the note does not contain
"[dup]" (marks a near-duplicate of another question). type_ok can move a question
to another type. Each type is filled up to its target in sheet order. The final
set goes to QA/data/qa_v1.jsonl.

Qualifiers: precision overall, by source and by qualifier type, with 95%
Wilson intervals, on rows whose triple is correct. Written to
QA/review/qualifier_precision.json.
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict

from openpyxl import load_workbook

from build_review import QUAL_LABELS, TARGETS


def rows(path: str) -> list[dict]:
    ws = load_workbook(path, data_only=True).active
    it = ws.iter_rows(values_only=True)
    headers = next(it)
    return [{h: ("" if v is None else str(v).strip()) for h, v in zip(headers, r)} for r in it]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def finalize_qa(args):
    path = os.path.join(args.review_dir, "qa_review.xlsx")
    if not os.path.exists(path):
        print(f"⏭️ {path} 없음")
        return
    data = rows(path)
    reviewed = [r for r in data if r["answerable"]]
    count, final, fails = Counter(), [], Counter()
    for r in reviewed:
        qtype = r["type"] if r["type_ok"] in ("", "ok") else r["type_ok"]
        ok = (r["answerable"] == "yes" and r["answer_ok"] in ("ok", "fixed") and r["unambiguous"] == "yes"
              and (qtype != "C1" or r["condition_needed"] == "yes"))
        if "[dup]" in r["note"]:
            ok = False
        if r["answer_ok"] == "fixed" and not r["fixed_answer"]:
            print(f"⚠️ {r['qid']}: answer_ok=fixed 인데 fixed_answer가 비어 있어 제외합니다")
            ok = False
        if not ok:
            for col, good in (("answerable", "yes"), ("unambiguous", "yes")):
                if r[col] != good:
                    fails[col] += 1
            if r["answer_ok"] == "wrong":
                fails["answer_wrong"] += 1
            if qtype == "C1" and r["condition_needed"] != "yes":
                fails["c1_condition_not_needed"] += 1
            if "[dup]" in r["note"]:
                fails["duplicate"] += 1
            continue
        fails["passed"] += 1
        if count[qtype] >= TARGETS[qtype]:
            continue
        count[qtype] += 1
        final.append({
            "qid": r["qid"], "title": r["title"], "type": qtype, "question": r["question"],
            "answer": r["fixed_answer"] if r["answer_ok"] == "fixed" else r["answer"],
            "answer_aliases": [a for a in r["answer_aliases"].split(" | ") if a],
            "condition": r["condition"] or None,
            "other_answers": [a for a in r["other_answers"].split(" | ") if a],
            "evidence": r["evidence"],
        })
    with open(args.output, "w", encoding="utf-8") as f:
        for q in final:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"✅ QA: 검토 {len(reviewed)}/{len(data)}개, 통과 {fails['passed']}개 "
          f"(통과율 {fails['passed'] / max(len(reviewed), 1):.0%}), 탈락 사유 "
          f"{ {k: v for k, v in fails.items() if k != 'passed'} }")
    print(f"   최종 {len(final)}개 {dict(count)} / 목표 {TARGETS}")
    print(f"   → {args.output}")


def finalize_qualifiers(args):
    path = os.path.join(args.review_dir, "qualifier_review.xlsx")
    if not os.path.exists(path):
        print(f"⏭️ {path} 없음")
        return
    data = [r for r in rows(path) if r["qual_label"] in QUAL_LABELS and r["triple_ok"]]
    on_ok = [r for r in data if r["triple_ok"] == "yes"]

    def summary(group: list) -> dict:
        k = sum(r["qual_label"] == "correct" for r in group)
        return {"n": len(group), "precision": round(k / len(group), 3) if group else None,
                "ci95": wilson(k, len(group)), "labels": dict(Counter(r["qual_label"] for r in group))}

    by_source, by_type = defaultdict(list), defaultdict(list)
    for r in on_ok:
        by_source["gold" if r["source"] == "gold" else "llm/both"].append(r)
        by_type[r["q_type"]].append(r)
    report = {
        "labelled": len(data),
        "triple_precision": {"n": len(data),
                             "precision": round(len(on_ok) / len(data), 3) if data else None,
                             "ci95": wilson(len(on_ok), len(data))},
        "qualifier_precision": summary(on_ok),
        "by_source": {k: summary(v) for k, v in sorted(by_source.items())},
        "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
    }
    out = os.path.join(args.review_dir, "qualifier_precision.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    qp = report["qualifier_precision"]
    print(f"✅ qualifier: 라벨 {len(data)}개, triple이 맞는 {qp['n']}개 중 정밀도 {qp['precision']} "
          f"(95% CI {qp['ci95']})")
    for k, v in report["by_source"].items():
        print(f"   {k}: {v['precision']} (n={v['n']}) {v['labels']}")
    print(f"   → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Read filled review spreadsheets")
    p.add_argument("--review-dir", default="./QA/review")
    p.add_argument("--output", default="./QA/data/qa_v1.jsonl")
    args = p.parse_args()
    finalize_qa(args)
    finalize_qualifiers(args)
