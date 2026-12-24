"""Run the two "why do qualifiers help" checks from start to finish.

  redocred  the original Re-DocRED triples only (what the added triples contribute)
  shuffled  the hyper contexts with qualifiers attached to the wrong facts
            (is it the content of a qualifier that helps, or just more words?)

Both are answered with the normal prompt (results/eval_why, next to the copied
answers of results/eval_full) and with the best-guess prompt (added to
results/eval_guess), then judged and scored. Every step skips what is already
done, so after a stop just run this file again.
"""
import os
import subprocess
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

FULL, WHY, GUESS = "./results/eval_full", "./results/eval_why", "./results/eval_guess"
OLD = "text,triple,hyper,oracle"


def judge(d: str, *extra: str) -> list[str]:
    return ["QA/judge.py", "--answers", f"{d}/answers.jsonl", "--output", f"{d}/judgements.jsonl", *extra]


def score(d: str) -> list[str]:
    return ["QA/score.py", "--answers", f"{d}/answers.jsonl", "--judgements", f"{d}/judgements.jsonl",
            "--output", f"{d}/scores.json", "--judge-check", f"{d}/judge_check.xlsx"]


STEPS = [
    ("답변: Re-DocRED 원본, qualifier 뒤섞기 (Qwen 392번)",
     ["QA/eval_rag.py", "--corpus", "all", "--aliases", "--systems", "redocred,shuffled",
      "--shuffle-from", f"{FULL}/answers.jsonl", "--reuse-from", f"{FULL}/answers.jsonl",
      "--reuse-systems", OLD, "--output", f"{WHY}/answers.jsonl"]),
    ("judge 채점 (392번)", judge(WHY, "--reuse-from", f"{FULL}/judgements.jsonl", "--reuse-systems", OLD)),
    ("답변: 같은 문맥, unknown 없이 추측 (Qwen 392번)",
     ["QA/eval_rag.py", "--corpus", "all", "--aliases", "--systems", "redocred,shuffled",
      "--reader-prompt", "guess", "--context-from", f"{WHY}/answers.jsonl", "--output", f"{GUESS}/answers.jsonl"]),
    ("judge 채점 (392번)", judge(GUESS)),
    ("점수: 원래 프롬프트", score(WHY)),
    ("점수: 추측 프롬프트", score(GUESS)),
]

if __name__ == "__main__":
    for k, (name, cmd) in enumerate(STEPS, 1):
        print(f"\n━━ {k}/{len(STEPS)} {name}", flush=True)
        if subprocess.run([sys.executable, *cmd]).returncode != 0:
            raise SystemExit(f"🛑 {k}단계에서 멈췄습니다. 위 메시지를 확인하고 이 파일을 다시 실행하면 이어서 진행됩니다.")
    print("\n✅ 모두 끝났습니다")
