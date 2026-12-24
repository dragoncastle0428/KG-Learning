"""Step 7: score the answers.

Per system, overall and by question group (C = conditioned C1-C3, S = simple
S1-S2, and each type):
  em, f1            SQuAD-style, best over the gold answer and its aliases
  judge             LLM-judge accuracy (if judgements.jsonl exists)
  retrieval_recall  share of questions whose context contains the gold answer
  c1_confusion      C1 only: share of predictions that match one of the
                    other_answers (the answer under a different condition)
Significance for hyper vs triple and hyper vs text: exact McNemar test on judge
(or EM) correctness, paired bootstrap 95% CI for the F1 difference.

Also writes results/eval/judge_check.xlsx (50 random judgements) for checking
the judge by hand, unless it already exists.
"""
import argparse
import json
import math
import os
import random
import re
import string
from collections import Counter, defaultdict

from openpyxl import Workbook


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def best(pred: str, golds: list[str]) -> tuple[float, float]:
    return (max(float(normalize(pred) == normalize(g)) for g in golds), max(f1(pred, g) for g in golds))


def in_context(golds: list[str], context: list[str]) -> bool:
    c = " " + normalize(" ".join(context)) + " "
    return any(f" {normalize(g)} " in c for g in golds if normalize(g))


def mcnemar_p(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test (binomial on the discordant pairs)."""
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(sum(a[i] - b[i] for i in idx) / m)
    diffs.sort()
    return (round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4))


def main(args):
    questions = {q["qid"]: q for q in load_jsonl(args.qa)}
    answers = load_jsonl(args.answers)
    judged = {}
    if os.path.exists(args.judgements):
        judged = {(r["qid"], r["system"]): r["correct"] for r in load_jsonl(args.judgements)}

    rows = defaultdict(dict)  # system -> qid -> metrics
    for a in answers:
        q = questions.get(a["qid"])
        if q is None:
            continue
        golds = [q["answer"]] + q.get("answer_aliases", [])
        em, f = best(a["prediction"], golds)
        rec = {"em": em, "f1": f, "recall": float(in_context(golds, a["context"])),
               "judge": judged.get((a["qid"], a["system"]))}
        if q["type"] == "C1" and q.get("other_answers"):
            other_em, other_f1 = best(a["prediction"], q["other_answers"])
            rec["confused"] = float((other_em or other_f1 >= 0.8) and not em)
        rows[a["system"]][a["qid"]] = rec

    groups = {"all": lambda t: True, "C": lambda t: t.startswith("C"), "S": lambda t: t.startswith("S")}
    for t in sorted({q["type"] for q in questions.values()}):
        groups[t] = (lambda tt: (lambda t: t == tt))(t)

    report = {"n_questions": len(questions), "systems": {}, "tests": {}}
    for system, per_q in rows.items():
        report["systems"][system] = {}
        for g, keep in groups.items():
            sel = [r for qid, r in per_q.items() if keep(questions[qid]["type"])]
            if not sel:
                continue
            js = [r["judge"] for r in sel if r["judge"] is not None]
            cs = [r["confused"] for r in sel if "confused" in r]
            report["systems"][system][g] = {
                "n": len(sel),
                "em": round(sum(r["em"] for r in sel) / len(sel), 4),
                "f1": round(sum(r["f1"] for r in sel) / len(sel), 4),
                "judge": round(sum(js) / len(js), 4) if js else None,
                "retrieval_recall": round(sum(r["recall"] for r in sel) / len(sel), 4),
                "c1_confusion": round(sum(cs) / len(cs), 4) if cs else None,
            }

    pairs = [("hyper", "triple"), ("hyper", "text"), ("hyper", "shuffled"), ("shuffled", "triple"),
             ("triple", "redocred"), ("hyper", "redocred")]
    for one, other in pairs:
        if one not in rows or other not in rows:
            continue
        for g in ("all", "C", "S"):
            qids = [qid for qid in rows[one] if qid in rows[other] and groups[g](questions[qid]["type"])]
            if not qids:
                continue
            use_judge = all(rows[s][qid]["judge"] is not None for s in (one, other) for qid in qids)
            key = "judge" if use_judge else "em"
            a = [bool(rows[one][qid][key]) for qid in qids]
            b = [bool(rows[other][qid][key]) for qid in qids]
            report["tests"][f"{one}_vs_{other}_{g}"] = {
                "n": len(qids), "metric": key, "mcnemar_p": round(mcnemar_p(a, b), 4),
                "f1_diff": round(sum(rows[one][q]["f1"] - rows[other][q]["f1"] for q in qids) / len(qids), 4),
                "f1_diff_ci95": bootstrap_diff([rows[one][q]["f1"] for q in qids],
                                               [rows[other][q]["f1"] for q in qids]),
            }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print(f"{'system':8s} {'group':5s} {'n':>4s} {'EM':>6s} {'F1':>6s} {'judge':>6s} {'recall':>7s} {'C1conf':>7s}")
    for system in ("closed", "text", "redocred", "triple", "shuffled", "hyper", "oracle"):
        for g, m in report["systems"].get(system, {}).items():
            if g in ("all", "C", "S"):
                fmt = lambda v: "   -  " if v is None else f"{v:6.3f}"
                print(f"{system:8s} {g:5s} {m['n']:4d} {m['em']:6.3f} {m['f1']:6.3f} {fmt(m['judge'])} "
                      f"{m['retrieval_recall']:7.3f} {fmt(m['c1_confusion']):>7s}")
    for k, v in report["tests"].items():
        print(f"{k}: McNemar p={v['mcnemar_p']} ({v['metric']}, n={v['n']}) | "
              f"F1 차이 {v['f1_diff']:+.3f} CI {v['f1_diff_ci95']}")
    print(f"→ {args.output}")

    if judged and not os.path.exists(args.judge_check):
        items = [(qid, s) for (qid, s) in judged if qid in questions]
        random.Random(1).shuffle(items)
        wb = Workbook()
        ws = wb.active
        ws.append(["qid", "system", "question", "gold", "aliases", "prediction", "judge_correct", "human_correct"])
        pred = {(a["qid"], a["system"]): a["prediction"] for a in answers}
        for qid, s in items[:50]:
            q = questions[qid]
            ws.append([qid, s, q["question"], q["answer"], " | ".join(q.get("answer_aliases", [])),
                       pred.get((qid, s), ""), "yes" if judged[(qid, s)] else "no", ""])
        wb.save(args.judge_check)
        print(f"📝 judge 확인용 50개 → {args.judge_check} (human_correct 열에 yes/no)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Score RAG answers")
    p.add_argument("--qa", default="./QA/data/qa_v1.jsonl")
    p.add_argument("--answers", default="./results/eval/answers.jsonl")
    p.add_argument("--judgements", default="./results/eval/judgements.jsonl")
    p.add_argument("--output", default="./results/eval/scores.json")
    p.add_argument("--judge-check", default="./results/eval/judge_check.xlsx")
    main(p.parse_args())
