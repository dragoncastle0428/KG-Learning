"""Step 6: LLM judge for every answer, with a model of another family (JUDGE_MODEL,
e.g. Mistral-Small-4 on ELM). The judge sees the question, the gold answer and
its aliases, and the prediction, never the system name or the context.

Calls are sequential; results are appended to results/eval/judgements.jsonl.
"""
import argparse
import json
import os
import sys
import time

from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Dataset"))
from llm_backend import last_call_info, list_models, llm_call  # noqa: E402


class Verdict(BaseModel):
    correct: bool


JUDGE_PROMPT = """Decide whether the predicted answer is correct for the question.
It is correct if it refers to the same thing as the gold answer (or one of the
accepted aliases), even if it is worded differently or is slightly more or less
specific. It is wrong if it names a different thing, a different date or place,
or says "unknown".

[Question] {question}
[Gold answer] {gold}
[Accepted aliases] {aliases}
[Predicted answer] {prediction}
"""


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(args):
    model = os.getenv("JUDGE_MODEL")
    if not model:
        print("🛑 .env 에 JUDGE_MODEL 을 넣어 주세요 (Qwen도 QA 생성 모델도 아닌 모델, 예: Mistral). ELM 모델:")
        for m in list_models():
            print("   ", m)
        raise SystemExit(1)
    questions = {q["qid"]: q for q in load_jsonl(args.qa)}
    answers = load_jsonl(args.answers)
    done = set()
    if os.path.exists(args.output):
        done = {(r["qid"], r["system"]) for r in load_jsonl(args.output)}
    reuse = [s for s in args.reuse_systems.split(",") if s]
    if args.reuse_from and reuse:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        copied = [r for r in load_jsonl(args.reuse_from)
                  if r["system"] in reuse and (r["qid"], r["system"]) not in done]
        with open(args.output, "a", encoding="utf-8") as f:
            for r in copied:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done |= {(r["qid"], r["system"]) for r in copied}
        print(f"♻️ {args.reuse_from} 에서 {', '.join(reuse)} 판정 {len(copied)}개를 그대로 가져왔습니다")
    todo = [a for a in answers if (a["qid"], a["system"]) not in done]
    print(f"🚀 judge {model} | 남은 판정 {len(todo)}개")

    t_run = time.time()
    for k, a in enumerate(todo, 1):
        q = questions[a["qid"]]
        prompt = JUDGE_PROMPT.format(question=q["question"], gold=q["answer"],
                                     aliases=" | ".join(q.get("answer_aliases", [])) or "none",
                                     prediction=a["prediction"])
        result = None
        for attempt in range(1, 4):
            result = llm_call(prompt, Verdict, model=model)
            if result is not None:
                break
            time.sleep(10)
        if result is None:
            raise SystemExit(f"🛑 {a['qid']} / {a['system']} 에서 3번 연속 실패. 다시 실행하면 이어서 진행됩니다.")
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": a["qid"], "system": a["system"], "correct": result.correct,
                                "judge": model}, ensure_ascii=False) + "\n")
        avg = (time.time() - t_run) / k
        print(f"[{k}/{len(todo)}] {a['qid']} {a['system']:6s} {'✅' if result.correct else '❌'} "
              f"({last_call_info()}) ⏳ 약 {avg * (len(todo) - k) / 60:.0f}분")
    print(f"\n✅ 완료 → {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="LLM judge (different model family) for RAG answers")
    p.add_argument("--qa", default="./QA/data/qa_v1.jsonl")
    p.add_argument("--answers", default="./results/eval/answers.jsonl")
    p.add_argument("--output", default="./results/eval/judgements.jsonl")
    p.add_argument("--reuse-from", default="", help="judgements.jsonl of an earlier run to copy from")
    p.add_argument("--reuse-systems", default="", help="systems whose judgements are copied, e.g. text,oracle")
    main(p.parse_args())
