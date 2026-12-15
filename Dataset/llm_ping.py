"""Quick ELM / OpenAI-compatible connection check.

Sends two tiny requests (thinking off, then as configured in .env) and prints
how long each took, so a slow or blocked endpoint shows up in seconds instead
of after a long extraction call.
"""

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
                max_retries=0)
model = os.getenv("LLM_MODEL")
print(f"endpoint={os.getenv('OPENAI_BASE_URL')}  model={model}")
print(f"LLM_THINKING = {os.getenv('LLM_THINKING', '(not set → 1)')}  "
      f"LLM_THINKING_BUDGET = {os.getenv('LLM_THINKING_BUDGET', '(not set)')}\n")

# A question that makes a reasoning model think a little, so the budget test shows a difference.
PROMPT = ("List the 5W1H context (who, what, when, where, why, how) of this sentence as JSON: "
          "'In 2013 AirAsia Zest suspended flights from Manila after a safety audit by the CAAP.'")

tests = [("thinking off", {"chat_template_kwargs": {"enable_thinking": False}})]
if os.getenv("LLM_THINKING", "1") != "0":
    tests.append(("thinking on", None))
    if os.getenv("LLM_THINKING_BUDGET"):
        b = int(os.getenv("LLM_THINKING_BUDGET"))
        tests.append((f"thinking on, budget {b}", {"thinking_token_budget": b}))

for name, extra in tests:
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT}],
            temperature=0, timeout=120, extra_body=extra)
        u = r.usage
        text = (r.choices[0].message.content or "").strip().replace("\n", " ")
        print(f"✅ {name}: {time.time() - t0:.1f}s | out {getattr(u, 'completion_tokens', '?')} tok | {text[-80:]!r}")
    except Exception as e:
        print(f"❌ {name}: {time.time() - t0:.1f}s | {type(e).__name__}: {str(e)[:300]}")
