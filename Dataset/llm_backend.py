"""LLM backend shared by the enrichment scripts.

Choose the backend with the LLM_BACKEND environment variable:

  LLM_BACKEND=gemini   (default) Gemini 2.5 Flash, rotating GEMINI_API_KEY1..N
  LLM_BACKEND=openai   any OpenAI-compatible endpoint, e.g. Edinburgh ELM

For an OpenAI-compatible endpoint set:
  OPENAI_BASE_URL   base URL of the endpoint (for ELM, the URL from the ELM API key page)
  OPENAI_API_KEY    API key
  LLM_MODEL         model name as the endpoint lists it (e.g. a Qwen model on ELM)
  LLM_THINKING      0 to switch off thinking in reasoning models (Qwen3.5).
                    Default 1: thinking on (slower, usually better extraction)
  LLM_THINKING_BUDGET  with thinking on, max reasoning tokens per call (vLLM
                    thinking_token_budget; ignored if the server does not support it)
  LLM_TIMEOUT       seconds per call (default 300, thinking can take a while)

Both backends return a parsed Pydantic object, or None if the call failed.
"""

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional, Type

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

BACKEND = os.getenv("LLM_BACKEND", "gemini").lower()

# Seconds to wait between documents. Gemini free tier needs a pause; a
# university endpoint usually does not. Override with LLM_SLEEP.
DEFAULT_SLEEP = {"gemini": 4.5, "openai": 0.0}
SLEEP_BETWEEN_DOCS = float(os.getenv("LLM_SLEEP", DEFAULT_SLEEP.get(BACKEND, 0.0)))


def _run_with_timeout(fn, timeout: int):
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(fn).result(timeout=timeout)


# ── Gemini ───────────────────────────────────────────────────────────────────

_gemini_keys = [os.getenv(f"GEMINI_API_KEY{i}") for i in range(1, 41) if os.getenv(f"GEMINI_API_KEY{i}")]
_gemini_key_idx = 0


def _gemini_call(prompt: str, schema: Type[BaseModel], timeout: int) -> Optional[BaseModel]:
    global _gemini_key_idx
    from google.genai import Client, types

    if not _gemini_keys:
        raise RuntimeError("LLM_BACKEND=gemini but no GEMINI_API_KEY1..N is set")

    attempts = 0
    while attempts < len(_gemini_keys):
        try:
            client = Client(api_key=_gemini_keys[_gemini_key_idx])
            response = _run_with_timeout(
                lambda: client.models.generate_content(
                    model=os.getenv("LLM_MODEL", "models/gemini-2.5-flash"),
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                ),
                timeout,
            )
            return response.parsed
        except FuturesTimeoutError:
            print(f"\n  ⏱️ [타임아웃 {timeout}s] 다음 키로 전환...")
            _gemini_key_idx = (_gemini_key_idx + 1) % len(_gemini_keys)
            attempts += 1
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["429", "quota", "403", "exhausted"]):
                print(f"\n  ⚠️ [키 {_gemini_key_idx+1} 한도 초과] 다음 키로 전환... ({e})")
                _gemini_key_idx = (_gemini_key_idx + 1) % len(_gemini_keys)
                attempts += 1
                time.sleep(2)
            elif any(x in err for x in ["503", "unavailable", "overloaded"]):
                print(f"\n  🚧 [503] 5초 대기 후 재시도. ({e})")
                attempts += 1
                time.sleep(5)
            else:
                print(f"\n  ⚠️ [처리 불가능한 에러] 스킵: {e}")
                return None

    print("\n  ❌ 모든 API 키 소진.")
    return None


# ── OpenAI-compatible (ELM etc.) ─────────────────────────────────────────────

# Time and token counts of the last successful call, for the caller's log line.
_last_call = threading.local()


def last_call_info() -> str:
    return getattr(_last_call, "info", "-")


def list_models() -> list[str]:
    """Model ids the OpenAI-compatible endpoint offers (for picking QA_GEN_MODEL / JUDGE_MODEL)."""
    return sorted(m.id for m in _get_openai_client().models.list().data)


_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY"),
            # The SDK retries timeouts twice on its own by default, which turned one
            # timed-out call into 3 x LLM_TIMEOUT. Retries are handled below instead.
            max_retries=0,
        )
    return _openai_client


def _extract_json(text: str) -> str:
    """Strip <think> blocks and ```json fences that open-weight models often add."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end != -1 else text


# Enum-like fields that open-weight models sometimes return in lower case
# ("when" instead of "WHEN"). They are upper-cased before validation.
_UPPERCASE_KEYS = {"qualifier", "h_type", "t_type", "new_type"}


def _uppercase_enums(obj):
    if isinstance(obj, dict):
        return {k: (v.strip().upper() if k in _UPPERCASE_KEYS and isinstance(v, str)
                    else _uppercase_enums(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_uppercase_enums(v) for v in obj]
    return obj


def parse_response(text: str, schema: Type[BaseModel]) -> BaseModel:
    return schema.model_validate(_uppercase_enums(json.loads(_extract_json(text))))


def _openai_call(prompt: str, schema: Type[BaseModel], timeout: int,
                 max_retries: int = 3, model: Optional[str] = None) -> Optional[BaseModel]:
    from openai import APITimeoutError

    client = _get_openai_client()
    model = model or os.getenv("LLM_MODEL")
    if not model:
        raise RuntimeError("LLM_BACKEND=openai but LLM_MODEL is not set")

    json_schema = schema.model_json_schema()
    schema_hint = (
        "\n\nReturn ONLY a JSON object that matches this JSON Schema, with no other text:\n"
        + json.dumps(json_schema)
    )
    # Try strict structured output first; fall back to plain JSON mode if the
    # endpoint does not support json_schema.
    formats = [
        {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": json_schema}},
        {"type": "json_object"},
    ]
    fmt_idx = 0

    # Qwen3.5 on vLLM/SGLang thinks by default; LLM_THINKING=0 switches it off.
    # These switches are vLLM/Qwen options; other models (OpenAI, Mistral) get none.
    is_qwen = "qwen" in model.lower()
    extra_body = None
    if is_qwen and os.getenv("LLM_THINKING", "1") == "0":
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    elif is_qwen and os.getenv("LLM_THINKING_BUDGET"):
        # vLLM: cap the reasoning tokens. Only works if the server enables it;
        # otherwise it is ignored, so check the token counts with llm_ping.py.
        extra_body = {"thinking_token_budget": int(os.getenv("LLM_THINKING_BUDGET"))}

    # Some OpenAI reasoning models reject temperature; it is dropped if the server says so.
    sampling = {"temperature": 0}

    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.time()
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt + schema_hint}],
                response_format=formats[fmt_idx],
                timeout=timeout,
                extra_body=extra_body,
                **sampling,
            )
            u = response.usage
            _last_call.info = (f"{time.time() - t0:.0f}s, in {getattr(u, 'prompt_tokens', '?')} / "
                               f"out {getattr(u, 'completion_tokens', '?')} tok") if u else f"{time.time() - t0:.0f}s"
            return parse_response(response.choices[0].message.content or "", schema)
        except APITimeoutError:
            print(f"\n  ⏱️ [타임아웃 {timeout}s] 재시도 {attempt}/{max_retries}")
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"\n  ⚠️ [JSON 파싱 실패] 재시도 {attempt}/{max_retries}: {str(e)[:200]}")
        except Exception as e:
            err = str(e).lower()
            if "temperature" in err and sampling:
                sampling = {}
                print("\n  ℹ️ 이 모델은 temperature를 지원하지 않아 기본값으로 다시 보냅니다")
                continue
            if "response_format" in err or "json_schema" in err or (
                    getattr(e, "status_code", None) == 400 and fmt_idx == 0):
                if fmt_idx + 1 < len(formats):
                    fmt_idx += 1
                    print("\n  ℹ️ json_schema 미지원 → json_object 모드로 전환")
                    continue
                print(f"\n  ⚠️ [response_format 미지원] 스킵: {e}")
                return None
            if any(x in err for x in ["429", "rate", "503", "unavailable", "overloaded", "502", "504"]):
                wait = 5 * attempt
                print(f"\n  🚧 [{str(e)[:80]}] {wait}초 대기 후 재시도 {attempt}/{max_retries}")
                time.sleep(wait)
            else:
                print(f"\n  ⚠️ [처리 불가능한 에러] 스킵: {e}")
                return None
    return None


# ── Public entry point ───────────────────────────────────────────────────────

def llm_call(prompt: str, schema: Type[BaseModel],
             timeout: int = int(os.getenv("LLM_TIMEOUT", "300")),
             model: Optional[str] = None) -> Optional[BaseModel]:
    """model overrides LLM_MODEL for this call (openai backend only), e.g. a
    different model for QA generation or judging."""
    if BACKEND == "gemini":
        return _gemini_call(prompt, schema, timeout)
    if BACKEND == "openai":
        return _openai_call(prompt, schema, timeout, model=model)
    raise ValueError(f"Unknown LLM_BACKEND: {BACKEND!r} (use 'gemini' or 'openai')")
