"""Step 2: generate candidate questions from the document text only.

The prompt holds the numbered sentences of the Re-DocRED document and nothing
from the v7 graph. Use a model of a different family from the one that built
v7 (QA_GEN_MODEL, e.g. an OpenAI model on ELM), so the questions do not mirror
what Qwen chose to extract.

Calls are sent one at a time. The output is appended per document, so a stopped
run continues where it left off.

Output (default QA/data/qa_candidates.jsonl): one line per document
  {"title", "cond_doc", "model", "questions": [...]}
"""
import argparse
import json
import os
import sys
import time
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Dataset"))
from llm_backend import BACKEND, last_call_info, list_models, llm_call  # noqa: E402

QTYPES = ["C1", "C2", "C3", "S1", "S2"]


class QACandidate(BaseModel):
    type: Literal["C1", "C2", "C3", "S1", "S2"]
    question: str
    answer: str = Field(description="Short answer copied from the document, at most 7 words")
    answer_aliases: List[str] = Field(default_factory=list,
                                      description="Other ways to write the same answer")
    evidence_sents: List[int] = Field(description="Numbers of the sentences that support the answer")
    condition: Optional[str] = Field(default=None,
                                     description="C1-C3 only: the condition in the question, e.g. 'WHERE: North America'")
    question_without_condition: Optional[str] = Field(default=None, description="C1 only")
    other_answers: List[str] = Field(default_factory=list,
                                     description="C1 only: answers the question would have under another condition")


class QAResult(BaseModel):
    questions: List[QACandidate]


PROMPT = """You are writing a question-answering test set. Read the document and write
{n} questions whose answers are stated in it.

Question types:
- C1 conditioned fact: the document gives the SAME relation two or more different answers
  under different conditions (time, place, role, edition, region...). Ask for one of them and
  put the condition in the question, so that only one answer is correct.
  Example: an album released in Europe on 17 May 1999 and in North America on 8 June 1999.
  Question: "When was the album Us and Them released in North America?" answer "8 June 1999",
  condition "WHERE: North America", question_without_condition "When was the album Us and
  Them released?", other_answers ["17 May 1999"].
- C2 ask for the condition: ask when, where, in what role, or under what circumstances a
  relation held. Example: "In what role did Jane Roe take part in the Battle of X?"
- C3 conditioned two-step: link two facts, and one of them needs a condition.
  Example: "Which city is the home ground of the team Jane Roe played for in 1998?"
- S1 simple fact: one relation with a single answer and no condition needed.
- S2 simple two-step: link two facts, no condition needed.

Rules:
- {mix}
- Write each question so that a reader who has NOT seen the document knows what it is
  about: use full names as written in the document, never "he", "the album", "the company".
  The question will be asked against thousands of other documents.
- The answer must be a short span copied from the document (at most 7 words). Do not put
  the answer inside the question.
- evidence_sents: the numbers in [brackets] of every sentence needed for the answer.
- Only write C1 when the document really gives two or more different answers for the same
  relation. other_answers must also be copied from the document.
- Do not write questions about the document's wording, counts of things, or opinions.
- If the document cannot support {n} good questions, return fewer.

[Document Title]: {title}
[Document]:
{text}
"""

MIX_COND = ("Write at least two conditioned questions (C1, C2 or C3) if the document supports them; "
            "the rest can be any type.")
MIX_ANY = "Choose the types that fit the document best; simple questions (S1, S2) are welcome."


def numbered_text(sents: list) -> str:
    return "\n".join(f"[{i}] {' '.join(s)}" for i, s in enumerate(sents))


def done_titles(path: str) -> set:
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.add(json.loads(line)["title"])
            except (json.JSONDecodeError, KeyError):
                raise SystemExit(f"🛑 {path} 의 마지막 줄이 깨져 있습니다(중간에 꺼진 경우). 그 줄을 지우고 다시 실행하세요.")
    return out


def main(args):
    if BACKEND != "openai":
        raise SystemExit("🛑 .env 에 LLM_BACKEND=openai 와 ELM 설정이 필요합니다.")
    model = os.getenv("QA_GEN_MODEL")
    if not model:
        print("🛑 .env 에 QA_GEN_MODEL 을 넣어 주세요 (Qwen이 아닌 모델). ELM이 제공하는 모델:")
        for m in list_models():
            print("   ", m)
        raise SystemExit(1)
    if "qwen" in model.lower():
        print("⚠️ QA_GEN_MODEL 이 Qwen 계열입니다. v7을 만든 모델과 같아서 독립성이 약해집니다.")

    with open(args.split, encoding="utf-8") as f:
        split = json.load(f)
    with open(args.gold, encoding="utf-8") as f:
        gold = {d["title"]: d for d in json.load(f)}
    cond = set(split["cond_docs"])
    titles = split["qa_docs"][:args.limit] if args.limit else split["qa_docs"]
    done = done_titles(args.output)
    todo = [t for t in titles if t not in done]
    print(f"🚀 QA 생성 model={model} | 전체 {len(titles)}개 중 남은 문서 {len(todo)}개")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    t_run = time.time()
    for k, title in enumerate(todo, 1):
        doc = gold[title]
        prompt = PROMPT.format(n=args.per_doc, mix=MIX_COND if title in cond else MIX_ANY,
                               title=title, text=numbered_text(doc["sents"]))
        result = None
        for attempt in range(1, 4):
            result = llm_call(prompt, QAResult, model=model)
            if result is not None:
                break
            print(f"❌ 실패 ({attempt}/3) - 10초 후 재시도")
            time.sleep(10)
        if result is None:
            raise SystemExit(f"🛑 '{title}' 에서 3번 연속 실패해서 멈춥니다. 다시 실행하면 이 문서부터 이어집니다.")
        rec = {"title": title, "cond_doc": title in cond, "model": model,
               "questions": [q.model_dump() for q in result.questions]}
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        types = ",".join(q.type for q in result.questions)
        avg = (time.time() - t_run) / k
        print(f"[{k}/{len(todo)}] '{title}' ({last_call_info()}) [{types}] "
              f"⏳ 남은 시간 약 {avg * (len(todo) - k) / 60:.0f}분")

    print(f"\n✅ 완료 → {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate QA candidates from document text")
    p.add_argument("--split", default="./QA/data/split.json")
    p.add_argument("--gold", default="./Dataset/Re-DocRED/train_revised.json")
    p.add_argument("--output", default="./QA/data/qa_candidates.jsonl")
    p.add_argument("--per-doc", type=int, default=3)
    p.add_argument("--limit", type=int, default=None, help="only the first N QA documents (pilot)")
    main(p.parse_args())
