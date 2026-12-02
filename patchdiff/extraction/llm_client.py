"""Thin client for an OpenAI-compatible endpoint (OpenRouter / OpenAI / Ollama / llama.cpp / vLLM) with JSON output.

Env knobs (all optional):
  LLM_MAX_TOKENS       output cap per call, default 12000 (reasoning models spend tokens thinking)
  LLM_RESPONSE_FORMAT  auto | json_schema | json_object | text   (default auto)
                       auto = try json_schema, then json_object, then plain text.
                       For OpenRouter + gpt-oss-120b, "text" matches what v1 did and avoids failed requests.
  LLM_BACKOFF_BASE     base sleep in seconds between retries, default 0.1
"""
import json
import os
import re
import time

from patchdiff import config


class LLMError(RuntimeError):
    pass


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


class LocalLLM:
    def __init__(self, base_url=None, model=None, api_key=None, timeout=60,
                 max_tokens=None, response_format=None, backoff_base=None):
        from openai import OpenAI
        self.model = model or config.LLM_MODEL
        self.client = OpenAI(base_url=base_url or config.LLM_BASE_URL,
                             api_key=api_key or config.LLM_API_KEY, timeout=timeout)
        self.max_tokens = int(max_tokens or os.environ.get("LLM_MAX_TOKENS", 12000))
        self.mode = (response_format or os.environ.get("LLM_RESPONSE_FORMAT", "auto")).lower()
        self.backoff_base = float(
            backoff_base if backoff_base is not None else os.environ.get("LLM_BACKOFF_BASE", 0.1)
        )
        self._dead = set()  # formats the endpoint rejected with a 400; not retried on this instance

    def _formats(self, schema, name):
        schema_fmt = ("json_schema", {"type": "json_schema",
                                      "json_schema": {"name": name, "schema": schema, "strict": True}})
        obj_fmt = ("json_object", {"type": "json_object"})
        text_fmt = ("text", None)
        if self.mode == "text":
            order = [text_fmt]
        elif self.mode == "json_object":
            order = [obj_fmt]
        elif self.mode == "json_schema":
            order = [schema_fmt] if schema else [obj_fmt]
        else:
            order = ([schema_fmt] if schema else []) + [obj_fmt, text_fmt]
        order = [(k, f) for k, f in order if k not in self._dead]
        return order or [text_fmt]

    def json_chat(self, system, user, schema=None, name="output", temperature=0.0,
                  retries=1, max_tokens=None):
        """Call the model and parse JSON leniently. Raises LLMError on failure (never returns junk)."""
        import openai
        last = None
        for attempt in range(retries + 1):
            for key, fmt in self._formats(schema, name):
                try:
                    kw = {"response_format": fmt} if fmt else {}
                    r = self.client.chat.completions.create(
                        model=self.model, temperature=temperature,
                        max_tokens=max_tokens or self.max_tokens,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": user}], **kw)
                    choice = r.choices[0]
                    if choice.finish_reason == "length":
                        raise LLMError("response hit max_tokens before finishing; raise LLM_MAX_TOKENS "
                                       "or lower LLM_BATCH_SIZE")
                    return parse_json(choice.message.content)
                except LLMError:
                    raise
                except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                    raise LLMError(f"LLM auth failed, check LLM_API_KEY and LLM_BASE_URL: {e}") from e
                except openai.BadRequestError as e:  # endpoint doesn't support this response_format
                    self._dead.add(key)
                    last = e
                except Exception as e:  # noqa: BLE001 - bad JSON, truncation, rate limit, transient error
                    last = e
            if attempt < retries and self.backoff_base > 0:
                time.sleep(self.backoff_base * (attempt + 1))
        raise LLMError(f"LLM call failed: {last}")