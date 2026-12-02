"""litellm CustomLogger that records every OpenRouter completion call as JSONL,
to diagnose the indefinite "reports N-1" stalls (a single community-report call
that blocks forever inside ``await ...completion_async`` with no exception).

Why this shape: a HARD-hung call never returns a response, so OpenRouter's
generation id can't be read off it directly. This logger instead captures
everything needed to corner the stall from both sides:

  * every SUCCESS logs the OpenRouter generation id (``gen-...``), the upstream
    provider OpenRouter actually routed to, latency, and token counts;
  * every FAILURE — our 120s ``timeout`` included — logs the exception class,
    the latency-until-failure, and a fingerprint of the prompt (length + sha1 +
    head/tail) so you can map the stalled call back to its community;
  * because the retry runs with ``allow_fallbacks: true``, the retry that finally
    succeeds is logged with ITS generation id + provider — so the OpenRouter
    activity dashboard shows the bad-vs-good upstream side by side.

So after a stall you can answer: which community wedged (prompt fingerprint),
how long it hung before the timeout fired (latency_s on the failure), and which
provider/gen-id the recovering retry landed on.

Enable by setting ``GRAPHRAG_OR_CALL_LOG=/path/to/or_calls.jsonl`` before the
build, or pass ``--log-calls`` to ``experiments.run_twophase``.

Summarize a captured log with::

    python -m experiments.or_call_logger experiments/<variant>/logs/or_calls.jsonl
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

_WRITE_LOCK = threading.Lock()


def _fingerprint(messages: Any) -> dict[str, Any]:
    """Stable, compact identity for a prompt so a stalled call is recognizable."""
    try:
        text = json.dumps(messages, default=str, sort_keys=True)
    except Exception:
        text = str(messages)
    raw = text.encode("utf-8", "replace")
    return {
        "len": len(text),
        "sha1": hashlib.sha1(raw).hexdigest()[:12],
        "head": text[:160],
        "tail": text[-160:],
    }


def _extract_response(response_obj: Any) -> dict[str, Any]:
    """Pull the OpenRouter generation id + routed provider off a completed call."""
    out: dict[str, Any] = {
        "gen_id": getattr(response_obj, "id", None),
        "model": getattr(response_obj, "model", None),
    }
    hidden = getattr(response_obj, "_hidden_params", None) or {}
    headers = hidden.get("additional_headers") or hidden.get("additional_args") or {}
    if not isinstance(headers, dict):
        headers = {}
    # OpenRouter reports the chosen UPSTREAM (Together / Fireworks / DeepInfra /
    # ...) in the response body's `provider` field — that is the value worth
    # diagnosing. Probe the body/header spots first; `custom_llm_provider` is
    # always just "openrouter" so it's only a last-resort fallback.
    out["provider"] = (
        _provider_from_body(response_obj)
        or headers.get("x-or-provider")
        or headers.get("openrouter-provider")
        or hidden.get("custom_llm_provider")
    )
    usage = getattr(response_obj, "usage", None)
    if usage is not None:
        out["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
        out["completion_tokens"] = getattr(usage, "completion_tokens", None)
    return out


def _provider_from_body(response_obj: Any) -> Any:
    """OpenRouter echoes the upstream it used as a top-level `provider` key."""
    for getter in (
        lambda: getattr(response_obj, "provider", None),
        lambda: response_obj.get("provider"),  # dict-like ModelResponse
        lambda: response_obj.model_extra.get("provider"),  # pydantic extras
    ):
        try:
            val = getter()
            if val:
                return val
        except Exception:
            continue
    return None


def _latency_s(start_time: Any, end_time: Any) -> float | None:
    try:
        return (end_time - start_time).total_seconds()
    except Exception:
        return None


def _exception_from(kwargs: dict, response_obj: Any) -> BaseException | None:
    exc = kwargs.get("exception")
    if isinstance(exc, BaseException):
        return exc
    if isinstance(response_obj, BaseException):
        return response_obj
    return None


class OpenRouterCallLogger(CustomLogger):
    """Append one JSONL record per completion outcome to ``path``."""

    def __init__(self, path: str) -> None:
        self._path = path

    def _write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, default=str)
        with _WRITE_LOCK, open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # graphrag drives the async path (acompletion); the sync hooks are wired too
    # so a non-async caller is still captured.
    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record_success(kwargs, response_obj, start_time, end_time)

    async def async_log_success_event(
        self, kwargs, response_obj, start_time, end_time
    ) -> None:
        self._record_success(kwargs, response_obj, start_time, end_time)

    def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._record_failure(kwargs, response_obj, start_time, end_time)

    async def async_log_failure_event(
        self, kwargs, response_obj, start_time, end_time
    ) -> None:
        self._record_failure(kwargs, response_obj, start_time, end_time)

    def _record_success(self, kwargs, response_obj, start_time, end_time) -> None:
        record: dict[str, Any] = {
            "event": "success",
            "latency_s": _latency_s(start_time, end_time),
        }
        record.update(_extract_response(response_obj))
        record["prompt"] = _fingerprint(kwargs.get("messages"))
        self._write(record)

    def _record_failure(self, kwargs, response_obj, start_time, end_time) -> None:
        exc = _exception_from(kwargs, response_obj)
        self._write({
            "event": "failure",
            "latency_s": _latency_s(start_time, end_time),
            "exception_type": type(exc).__name__ if exc else None,
            "exception": str(exc)[:300] if exc else None,
            "model": (kwargs.get("model") if isinstance(kwargs, dict) else None),
            "prompt": _fingerprint(
                kwargs.get("messages") if isinstance(kwargs, dict) else None
            ),
        })


_installed = False


def install(path: str | None = None) -> str | None:
    """Append the logger to ``litellm.callbacks``. Idempotent.

    ``path`` falls back to ``GRAPHRAG_OR_CALL_LOG``. Returns the active path, or
    None if no path was given (logging stays off — zero overhead).
    """
    global _installed
    path = path or os.environ.get("GRAPHRAG_OR_CALL_LOG")
    if not path or _installed:
        return path if _installed else None
    import litellm

    existing = list(getattr(litellm, "callbacks", []) or [])
    litellm.callbacks = [*existing, OpenRouterCallLogger(path)]
    _installed = True
    return path


def summarize(path: str) -> None:
    """Print a stall-focused digest of a captured JSONL log."""
    successes: list[dict] = []
    failures: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            (successes if rec.get("event") == "success" else failures).append(rec)

    print(
        f"calls: {len(successes) + len(failures)}  "
        f"success: {len(successes)}  failure: {len(failures)}"
    )

    lat = sorted(r["latency_s"] for r in successes if r.get("latency_s") is not None)
    if lat:

        def pct(p: float) -> float:
            return lat[min(len(lat) - 1, int(p / 100 * len(lat)))]

        print(
            f"success latency_s  p50={pct(50):.1f}  p90={pct(90):.1f}  "
            f"p99={pct(99):.1f}  max={lat[-1]:.1f}"
        )

    providers: dict[str, int] = {}
    for r in successes:
        providers[str(r.get("provider"))] = providers.get(str(r.get("provider")), 0) + 1
    if providers:
        print("provider breakdown (success):")
        for prov, n in sorted(providers.items(), key=lambda x: -x[1]):
            print(f"  {n:5d}  {prov}")

    if failures:
        print("\nFAILURES (the stall candidates):")
        for r in failures:
            fp = r.get("prompt") or {}
            print(
                f"  {r.get('exception_type')}  latency_s={r.get('latency_s')}  "
                f"prompt[sha1={fp.get('sha1')} len={fp.get('len')}]"
            )
            print(f"     head: {fp.get('head')!r}")
    else:
        print("\nno failures recorded.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m experiments.or_call_logger <or_calls.jsonl>")
    summarize(sys.argv[1])
