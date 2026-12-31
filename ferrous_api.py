#!/usr/bin/env python3
"""OpenAI-compatible HTTP wrapper around the FerrousLLM CLI.

FerrousLLM is terminal-only; this wrapper exposes it as a small local API:

    GET  /                     local web chat interface
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions

Each chat request runs one `ferrous-llm run` invocation (the model is
reloaded per request, ~4s on the reference laptop) and requests are
serialised with a lock so only one generation uses the GPU at a time.

Configuration is entirely through environment variables; nothing
machine-specific is hard-coded:

    FERROUS_BIN        path to the ferrous-llm binary   (required)
    FERROUS_MODEL      path to a GGUF model file         (required)
    FERROUS_HOST       bind address        (default: 127.0.0.1)
    FERROUS_PORT       bind port           (default: 11436)
    FERROUS_MODEL_NAME name reported via the API (default: ferrous-local)
    FERROUS_CTX        context length      (default: 8192)
    FERROUS_THREADS    CPU worker threads  (default: 0 = auto)
    FERROUS_TIMEOUT    generation seconds, 0 = none (default: 300)
    FERROUS_LOCK_WAIT  seconds to wait for GPU (default: 5)
    FERROUS_API_KEY    if set, require `Authorization: Bearer <key>`
    FERROUS_THINK      "1" to allow <think> blocks (default: suppress)
    FERROUS_SYSTEM_PROMPT  default system prompt, used only when a
                       request carries no system/developer message
                       (default: unset; the web UI pre-fills its own)

Generation defaults (when a request omits them): temperature 0.7,
max_tokens 2048 (capped at half a small FERROUS_CTX), hard cap 4096.

Loop mode (non-standard extension, ignored by plain OpenAI clients):
send `"loop": true` or `"loop": {"mode": "refine"|"continue",
"max_iterations": 3}` (flat `loop_mode` / `loop_max_iterations` also
work). "refine" re-runs the model over its own draft, checking and
improving it each pass, stopping early on a LOOP_DONE marker or an
unchanged draft. "continue" automatically continues a reply that hit
the token cap, concatenating chunks. Iterations are capped at 8,
usage/telemetry in the response sum every pass, and the result is
reported under `ferrous.loop`.

Pure standard library; no dependencies.
"""

import hmac
import json
import math
import os
import re
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2048
MAX_TOKENS_CAP = 4096
# Pre-filled in the web UI; also a good FERROUS_SYSTEM_PROMPT value.
# High temperature + no system prompt made the model ramble into long
# essays that hit the old 1024-token cap mid-sentence.
LOOP_DEFAULT_ITERATIONS = 3
LOOP_MAX_ITERATIONS = 8
LOOP_MODES = ("refine", "continue")
DEFAULT_SYSTEM_PROMPT = (
    "Be clear, accurate and concise. Finish every section; if the topic "
    "is large, cover it briefly rather than cutting off mid-thought. "
    "Do not invent terms, numbers or citations.")


class ConfigError(ValueError):
    pass


class ValidationError(ValueError):
    def __init__(self, message, param=None, code="invalid_request", status=400):
        super().__init__(message)
        self.param = param
        self.code = code
        self.status = status


def _env_int(name, default, minimum, maximum):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        # Reject floats/bools-as-text and surrounding junk; int() alone
        # would also accept underscores such as "1_000".
        if not re.fullmatch(r"[+-]?\d+", raw.strip()):
            raise ValueError
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}")
    return value


def _env_float(name, default, minimum, maximum):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be >= {minimum} and <= {maximum}")
    return value


def _load_config():
    think_raw = os.environ.get("FERROUS_THINK", "0").strip().lower()
    if think_raw not in ("0", "1", "true", "false", "yes", "no"):
        raise ConfigError("FERROUS_THINK must be 0 or 1")
    host = os.environ.get("FERROUS_HOST", "127.0.0.1").strip()
    if not host or any(c.isspace() for c in host):
        raise ConfigError("FERROUS_HOST must be a non-empty bind address")
    model_name = os.environ.get("FERROUS_MODEL_NAME", "ferrous-local").strip()
    if not model_name or len(model_name) > 200:
        raise ConfigError("FERROUS_MODEL_NAME must be 1-200 characters")
    system_prompt = os.environ.get("FERROUS_SYSTEM_PROMPT", "").strip()
    if len(system_prompt) > 4000:
        raise ConfigError("FERROUS_SYSTEM_PROMPT must be at most 4000 characters")
    return {
        "bin": os.environ.get("FERROUS_BIN", ""),
        "model_path": os.environ.get("FERROUS_MODEL", ""),
        "host": host,
        "port": _env_int("FERROUS_PORT", 11436, 1, 65535),
        "model_name": model_name,
        "ctx": _env_int("FERROUS_CTX", 8192, 128, 1_048_576),
        "threads": _env_int("FERROUS_THREADS", 0, 0, 1024),
        "timeout": _env_float("FERROUS_TIMEOUT", 300.0, 0, 86400),
        "lock_wait": _env_float("FERROUS_LOCK_WAIT", 5.0, 0, 3600),
        "api_key": os.environ.get("FERROUS_API_KEY", ""),
        "think": think_raw in ("1", "true", "yes"),
        "system_prompt": system_prompt,
    }


try:
    _CONFIG = _load_config()
    _CONFIG_ERROR = None
except ConfigError as exc:  # reported cleanly by main(), import stays safe
    _CONFIG = {
        "bin": "", "model_path": "", "host": "127.0.0.1", "port": 11436,
        "model_name": "ferrous-local", "ctx": 8192, "threads": 0,
        "timeout": 300.0, "lock_wait": 5.0, "api_key": "", "think": False,
        "system_prompt": "",
    }
    _CONFIG_ERROR = str(exc)

BIN = _CONFIG["bin"]
MODEL_PATH = _CONFIG["model_path"]
HOST = _CONFIG["host"]
PORT = _CONFIG["port"]
MODEL_NAME = _CONFIG["model_name"]
CTX = _CONFIG["ctx"]
THREADS = _CONFIG["threads"]
TIMEOUT = _CONFIG["timeout"]
LOCK_WAIT_S = _CONFIG["lock_wait"]
API_KEY = _CONFIG["api_key"]
THINK = _CONFIG["think"]
SYSTEM_PROMPT = _CONFIG["system_prompt"]

MAX_BODY_BYTES = 1_048_576          # 1 MiB JSON body
MAX_MESSAGES = 128
MAX_PROMPT_CHARS = 32_000  # prompt is a CLI argv element; stay under ARG_MAX
ALLOWED_ROLES = {"system", "developer", "user", "assistant"}

GPU_LOCK = threading.Lock()
STARTED = time.time()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def flatten_messages(messages):
    """Turn validated OpenAI-style messages into a single prompt string."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, list):  # content-parts form
            content = "".join(p["text"] for p in content)
        content = content.strip()
        # Prevent forged turns in the flattened transcript. A marker at the
        # start is safe (it follows "User: " etc. on the same line); escape
        # markers that begin a later paragraph/line.
        content = re.sub(
            r"(\n\s*\n\s*)(System|Developer|Assistant|User)(\s*:)",
            r"\1\\\2\3", content, flags=re.I)
        content = re.sub(
            r"(\n)(System|Developer|Assistant|User)(\s*:)",
            r"\1\\\2\3", content, flags=re.I)
        if not content:
            continue
        if role in ("system", "developer"):
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    if len(parts) == 1 and parts[0].startswith("User: "):
        return parts[0][len("User: "):]
    parts.append("Assistant:")
    return "\n\n".join(parts)


def estimate_tokens(text):
    """Conservative token estimate (no tokenizer available)."""
    return int(len(text) / 3.0) + 16


def fit_prompt(messages, prompt, max_tokens):
    """Trim oldest history so prompt + reply fit the context window.

    FerrousLLM errors out ("Context length exceeded") when prompt +
    generation exceed FERROUS_CTX, which in a chat UI looks like the
    model thinking forever with no reply once history grows. Drop the
    oldest non-system turns (keeping the latest user message) until
    the estimate fits; a single oversized message is a clear 400.
    Returns (prompt, trimmed_count).
    """
    budget = CTX - max_tokens - 16
    if budget < 64:
        raise ValidationError(
            "max_tokens leaves no room for a prompt in the "
            f"{CTX}-token context; lower max_tokens or raise FERROUS_CTX",
            "max_tokens", "context_length_exceeded")
    if estimate_tokens(prompt) <= budget:
        return prompt, 0
    kept = list(messages)
    trimmed = 0
    while estimate_tokens(prompt) > budget:
        # Oldest droppable: not system/developer, not the final message.
        idx = next((i for i, m in enumerate(kept[:-1])
                    if m["role"] not in ("system", "developer")), None)
        if idx is None:
            raise ValidationError(
                "prompt is too long for the "
                f"{CTX}-token context; clear the chat or shorten it",
                "messages", "context_length_exceeded")
        del kept[idx]
        trimmed += 1
        prompt = flatten_messages(kept)
    return prompt, trimmed


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValidationError("messages must be a non-empty array", "messages")
    if len(messages) > MAX_MESSAGES:
        raise ValidationError(
            f"messages must contain at most {MAX_MESSAGES} items", "messages")
    normalised = []
    total_chars = 0
    has_user = False
    for i, msg in enumerate(messages):
        param = f"messages[{i}]"
        if not isinstance(msg, dict):
            raise ValidationError("each message must be an object", param)
        role = msg.get("role")
        if not isinstance(role, str) or role.strip().lower() not in ALLOWED_ROLES:
            raise ValidationError(
                "role must be one of system, developer, user, assistant",
                f"{param}.role")
        role = role.strip().lower()
        if "content" not in msg:
            raise ValidationError("content is required", f"{param}.content")
        content = msg["content"]
        if isinstance(content, str):
            total_chars += len(content)
            normalised.append({"role": role, "content": content})
        elif isinstance(content, list):
            if not content:
                raise ValidationError(
                    "content parts must not be empty", f"{param}.content")
            parts = []
            for j, part in enumerate(content):
                pparam = f"{param}.content[{j}]"
                if not isinstance(part, dict):
                    raise ValidationError(
                        "each content part must be an object", pparam)
                if part.get("type") != "text":
                    raise ValidationError(
                        "only text content parts are supported",
                        f"{pparam}.type", "unsupported_content_type")
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValidationError(
                        "text content part requires a string 'text'",
                        f"{pparam}.text")
                total_chars += len(text)
                parts.append({"type": "text", "text": text})
            normalised.append({"role": role, "content": parts})
        else:
            raise ValidationError(
                "content must be a string or an array of text parts",
                f"{param}.content")
        if total_chars > MAX_PROMPT_CHARS:
            raise ValidationError(
                f"messages exceed {MAX_PROMPT_CHARS} characters", "messages")
        if role == "user":
            has_user = True
    if not has_user:
        raise ValidationError(
            "at least one user message is required", "messages")
    prompt = flatten_messages(normalised)
    if not prompt.strip() or prompt.strip() == "Assistant:":
        raise ValidationError("messages must not be empty", "messages")
    return normalised, prompt


def validate_request(req):
    """Validate a chat-completions body; return normalised options."""
    if not isinstance(req, dict):
        raise ValidationError("request body must be a JSON object")

    model = req.get("model", MODEL_NAME)
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise ValidationError("model must be a non-empty string", "model")
    if model.strip() != MODEL_NAME:
        raise ValidationError(
            f"model '{model.strip()}' not found", "model",
            "model_not_found", status=404)

    messages, prompt = validate_messages(req.get("messages"))
    if SYSTEM_PROMPT and not any(
            m["role"] in ("system", "developer") for m in messages):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        prompt = flatten_messages(messages)

    # max_tokens / max_completion_tokens (newer OpenAI name)
    max_tokens = req.get("max_tokens")
    max_completion = req.get("max_completion_tokens")
    if (max_tokens is not None and max_completion is not None
            and max_tokens != max_completion):
        raise ValidationError(
            "max_tokens and max_completion_tokens must agree", "max_tokens")
    if max_tokens is None:
        max_tokens = max_completion
    if max_tokens is None:
        # 2048 by default, but never more than half a small context so
        # omitting max_tokens cannot 400 on a low FERROUS_CTX.
        max_tokens = min(DEFAULT_MAX_TOKENS, max(256, CTX // 2))
    if not _is_int(max_tokens) or not 1 <= max_tokens <= MAX_TOKENS_CAP:
        raise ValidationError(
            f"max_tokens must be an integer between 1 and {MAX_TOKENS_CAP}",
            "max_tokens")

    prompt, trimmed_messages = fit_prompt(messages, prompt, max_tokens)

    temperature = req.get("temperature", DEFAULT_TEMPERATURE)
    if not _is_number(temperature) or not 0 <= temperature <= 2:
        raise ValidationError(
            "temperature must be a number between 0 and 2", "temperature")
    temperature = float(temperature)

    top_p = req.get("top_p")
    if top_p is not None:
        if not _is_number(top_p) or not 0 < top_p <= 1:
            raise ValidationError(
                "top_p must be a number greater than 0 and at most 1", "top_p")
        top_p = float(top_p)

    seed = req.get("seed")
    if seed is not None and (not _is_int(seed)
                             or not 0 <= seed <= 2_147_483_647):
        raise ValidationError(
            "seed must be an integer between 0 and 2147483647", "seed")

    stream = req.get("stream", False)
    if not isinstance(stream, bool):
        raise ValidationError("stream must be a boolean", "stream")
    stream_options = req.get("stream_options")
    include_usage = False
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise ValidationError(
                "stream_options must be an object", "stream_options")
        unknown = set(stream_options) - {"include_usage"}
        if unknown:
            raise ValidationError(
                "unsupported stream_options field", "stream_options",
                "unsupported_parameter")
        include_usage = stream_options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            raise ValidationError(
                "stream_options.include_usage must be a boolean",
                "stream_options.include_usage")
    if req.get("logprobs") not in (None, False):
        raise ValidationError("logprobs is not supported", "logprobs",
                              "unsupported_parameter")
    if req.get("top_logprobs") is not None:
        raise ValidationError("top_logprobs is not supported", "top_logprobs",
                              "unsupported_parameter")
    if req.get("logit_bias") not in (None, {}):
        raise ValidationError("logit_bias is not supported", "logit_bias",
                              "unsupported_parameter")
    user = req.get("user")
    if user is not None and (not isinstance(user, str) or len(user) > 512):
        raise ValidationError("user must be a string", "user")

    n = req.get("n", 1)
    if not _is_int(n) or n != 1:
        raise ValidationError("only n=1 is supported", "n",
                              "unsupported_parameter")

    # Reject features we cannot honour instead of silently ignoring them.
    for field in ("tools", "tool_choice", "functions", "function_call"):
        if req.get(field) not in (None, [], "none", "auto"):
            raise ValidationError(f"{field} is not supported", field,
                                  "unsupported_parameter")
    response_format = req.get("response_format")
    if response_format is not None:
        if (not isinstance(response_format, dict)
                or response_format.get("type", "text") != "text"):
            raise ValidationError(
                "only response_format type 'text' is supported",
                "response_format", "unsupported_parameter")
    for field in ("presence_penalty", "frequency_penalty"):
        value = req.get(field, 0)
        if not _is_number(value) or not -2 <= value <= 2:
            raise ValidationError(
                f"{field} must be a number between -2 and 2", field)
        if value != 0:
            raise ValidationError(f"{field} is not supported", field,
                                  "unsupported_parameter")
    stop = req.get("stop")
    if stop not in (None, [], ""):
        raise ValidationError("stop sequences are not supported", "stop",
                              "unsupported_parameter")

    # Loop mode extension: bool, object, and/or flat fields.
    loop_raw = req.get("loop", False)
    loop_enabled = False
    loop_mode = "refine"
    loop_iterations = LOOP_DEFAULT_ITERATIONS
    if isinstance(loop_raw, bool):
        loop_enabled = loop_raw
    elif isinstance(loop_raw, dict):
        unknown = set(loop_raw) - {"enabled", "mode", "max_iterations",
                                   "iterations"}
        if unknown:
            raise ValidationError(
                "unsupported loop field", "loop", "unsupported_parameter")
        enabled = loop_raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValidationError("loop.enabled must be a boolean",
                                  "loop.enabled")
        loop_enabled = enabled
        if "mode" in loop_raw:
            loop_mode = loop_raw["mode"]
        iters = loop_raw.get("max_iterations", loop_raw.get("iterations"))
        if ("max_iterations" in loop_raw and "iterations" in loop_raw
                and loop_raw["max_iterations"] != loop_raw["iterations"]):
            raise ValidationError(
                "loop.max_iterations and loop.iterations must agree",
                "loop.max_iterations")
        if iters is not None:
            loop_iterations = iters
    else:
        raise ValidationError(
            "loop must be a boolean or an object", "loop")
    if "loop_mode" in req:
        if req["loop_mode"] != loop_mode and isinstance(loop_raw, dict) \
                and "mode" in loop_raw:
            raise ValidationError(
                "loop_mode and loop.mode must agree", "loop_mode")
        loop_mode = req["loop_mode"]
        loop_enabled = True
    if "loop_max_iterations" in req:
        if (req["loop_max_iterations"] != loop_iterations
                and isinstance(loop_raw, dict)
                and ("max_iterations" in loop_raw
                     or "iterations" in loop_raw)):
            raise ValidationError(
                "loop_max_iterations and loop.max_iterations must agree",
                "loop_max_iterations")
        loop_iterations = req["loop_max_iterations"]
        loop_enabled = True
    if not isinstance(loop_mode, str) or loop_mode not in LOOP_MODES:
        raise ValidationError(
            "loop mode must be 'refine' or 'continue'", "loop.mode")
    if (not _is_int(loop_iterations)
            or not 1 <= loop_iterations <= LOOP_MAX_ITERATIONS):
        raise ValidationError(
            f"loop max_iterations must be an integer between 1 and "
            f"{LOOP_MAX_ITERATIONS}", "loop.max_iterations")

    return {
        "model": model.strip(),
        "messages": messages,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": stream,
        "include_usage": include_usage,
        "trimmed_messages": trimmed_messages,
        "loop": {"enabled": loop_enabled, "mode": loop_mode,
                 "max_iterations": loop_iterations},
    }


def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<think>.*", "", text, flags=re.S)  # unterminated tail
    text = text.replace("</think>", "").replace("<think>", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_telemetry(stderr):
    """Pull token counts / speed out of FerrousLLM's stderr telemetry."""
    info = {}
    m = re.search(
        r"Prompt Eval\s*:\s*(\d+) tok(?:\s+in\s+(\d+(?:\.\d+)?)\s*ms)?"
        r"(?:\s*=>\s*(\d+(?:\.\d+)?) T/s)?", stderr)
    if m:
        info["prompt_tokens"] = int(m.group(1))
        if m.group(2):
            info["prompt_eval_ms"] = float(m.group(2))
        if m.group(3):
            info["prompt_tok_s"] = float(m.group(3))
    m = re.search(
        r"Decode\s*:\s*(\d+) tok(?:\s+in\s+(\d+(?:\.\d+)?)\s*ms)?"
        r"\s*=>\s*(\d+(?:\.\d+)?) T/s", stderr)
    if m:
        info["completion_tokens"] = int(m.group(1))
        if m.group(2):
            info["decode_ms"] = float(m.group(2))
        info["decode_tok_s"] = float(m.group(3))
    return info


class BusyError(RuntimeError):
    pass


class EmptyCompletionError(RuntimeError):
    pass


class ContextLengthError(RuntimeError):
    pass


def run_ferrous(prompt, max_tokens, temperature, top_p, seed):
    if _CONFIG_ERROR:
        raise RuntimeError(f"configuration error: {_CONFIG_ERROR}")
    # NOTE: FerrousLLM CLI takes the prompt via --prompt argv, so prompt
    # text is visible in ps//proc to local users. MAX_PROMPT_CHARS keeps
    # it well under ARG_MAX; prefer stdin/--prompt-file if upstream adds it.
    cmd = [
        BIN, "run",
        "--model", MODEL_PATH,
        "--prompt", prompt,
        "--chat",
        "--max-tokens", str(max_tokens),
        "--ctx", str(CTX),
        "--threads", str(THREADS),
        "--temp", str(temperature),
    ]
    if top_p is not None:
        cmd += ["--top-p", str(top_p)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    cmd.append("--think" if THINK else "--no-think")
    # Fail fast when busy instead of queueing for the generation timeout.
    if not GPU_LOCK.acquire(timeout=LOCK_WAIT_S):
        raise BusyError("another generation is still running")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace",
            stdin=subprocess.DEVNULL, timeout=TIMEOUT or None,
        )
    finally:
        GPU_LOCK.release()
    if proc.returncode != 0:
        if "Context length exceeded" in proc.stderr:
            raise ContextLengthError(
                "prompt is too long for the context window; "
                "clear the chat or shorten it")
        raise RuntimeError(
            f"ferrous-llm exited {proc.returncode}: {proc.stderr.strip()[-500:]}"
        )
    text = proc.stdout.strip()
    if not THINK:
        text = strip_think(text)
    return text, parse_telemetry(proc.stderr)



def _finish_reason(text, tele, max_tokens):
    completion_tokens = tele.get("completion_tokens", 0)
    prompt_tokens = tele.get("prompt_tokens", 0)
    if completion_tokens > 0 and (
            not text or completion_tokens >= max_tokens - 1
            or prompt_tokens + completion_tokens >= CTX - 2):
        return "length"
    return "stop"


def _aggregate_telemetry(teles):
    """Sum usage across loop passes; speeds are token-weighted."""
    agg = {}
    for key in ("prompt_tokens", "completion_tokens",
                "prompt_eval_ms", "decode_ms"):
        values = [t[key] for t in teles if t.get(key) is not None]
        if values:
            agg[key] = sum(values)
    # Derive missing durations from reported speeds so weighting works.
    for tok_key, ms_key, speed_key in (
            ("prompt_tokens", "prompt_eval_ms", "prompt_tok_s"),
            ("completion_tokens", "decode_ms", "decode_tok_s")):
        if ms_key not in agg:
            ms = sum(t[tok_key] / t[speed_key] * 1000
                     for t in teles
                     if t.get(tok_key) and t.get(speed_key))
            if ms:
                agg[ms_key] = ms
    if agg.get("decode_ms"):
        agg["decode_tok_s"] = round(
            agg.get("completion_tokens", 0) / (agg["decode_ms"] / 1000), 2)
    if agg.get("prompt_eval_ms"):
        agg["prompt_tok_s"] = round(
            agg.get("prompt_tokens", 0) / (agg["prompt_eval_ms"] / 1000), 2)
    for key in ("prompt_eval_ms", "decode_ms"):
        if key in agg:
            agg[key] = round(agg[key], 2)
    return agg


def _loop_base_messages(messages):
    """System/developer turns + latest user turn: the loop's focus."""
    base = [m for m in messages if m["role"] in ("system", "developer")]
    users = [m for m in messages if m["role"] == "user"]
    if users:
        base.append(users[-1])
    return base


def _clip_middle(text, limit=14000):
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head] + "\n[... middle omitted ...]\n" + text[-(limit-head):]


def generate_loop(opts):
    """Run one generation, or loop passes when loop mode is enabled.

    Returns (text, aggregated_telemetry, finish_reason, loop_info,
    trimmed_messages). Each pass is a full CLI invocation (the model
    reloads), so loop mode trades latency for a checked/continued
    reply. Refine passes run at temperature capped to 0.7.
    """
    loop = opts.get("loop") or {"enabled": False, "mode": "refine",
                                 "max_iterations": 1}
    max_iterations = loop["max_iterations"] if loop["enabled"] else 1
    mode = loop["mode"]
    teles = []
    trimmed_total = opts.get("trimmed_messages", 0)
    text = ""
    finish = "stop"
    stopped = "single" if max_iterations == 1 else "max_iterations"
    iterations = 0
    for i in range(1, max_iterations + 1):
        if i == 1:
            prompt = opts["prompt"]
            temperature = opts["temperature"]
        else:
            base = _loop_base_messages(opts["messages"])
            if mode == "refine":
                instruction = (
                    f"Loop pass {i} of {max_iterations}. Check the draft "
                    "above against the request: correctness, completeness, "
                    "and clarity. If it is already complete and correct, "
                    "reply with LOOP_DONE on the first line, then the final "
                    "answer unchanged. Otherwise reply with only the "
                    "improved complete final answer. Do not mention the "
                    "loop, the draft, or your checking.")
                draft = _clip_middle(text)
                temperature = min(opts["temperature"], 0.7)
            else:  # continue
                tail = text[-120:].replace("\n", "\\n")
                instruction = (
                    "The reply above was cut off mid-answer. Its final "
                    f'characters are: "{tail}". Continue directly from '
                    "there: your first characters must be the next "
                    "characters of that same reply. Do not restart, do "
                    "not repeat any earlier part, do not renumber a list "
                    "from the beginning, and finish the answer.")
                draft = text[-12000:]
                temperature = opts["temperature"]
            messages = base + [
                {"role": "assistant", "content": draft},
                {"role": "user", "content": instruction},
            ]
            try:
                prompt, trimmed = fit_prompt(
                    messages, flatten_messages(messages),
                    opts["max_tokens"])
            except ValidationError:
                stopped = "context"
                break
            trimmed_total += trimmed
        seed = opts["seed"] + i - 1 if opts["seed"] is not None else None
        chunk, tele = run_ferrous(
            prompt, opts["max_tokens"], temperature, opts["top_p"], seed)
        teles.append(tele)
        iterations = i
        finish = _finish_reason(chunk, tele, opts["max_tokens"])
        if i == 1:
            text = chunk
            if not text and tele.get("completion_tokens", 0) == 0:
                raise EmptyCompletionError("empty completion")
            if max_iterations == 1:
                break
            if mode == "continue" and finish != "length":
                stopped = "completed"
                break
            continue
        if mode == "refine":
            done = False
            if chunk.startswith("LOOP_DONE"):
                done = True
                chunk = chunk[len("LOOP_DONE"):].lstrip(" :\n")
            if not chunk:
                stopped = "done_marker" if done else "empty_iteration"
                finish = "stop" if done else finish
                break
            unchanged = chunk.strip() == text.strip()
            text = chunk
            if done:
                stopped = "done_marker"
                finish = "stop"
                break
            if unchanged:
                stopped = "unchanged"
                finish = "stop"
                break
        else:  # continue: concatenate
            # Small models sometimes restart instead of continuing
            # (sometimes with literal \\n instead of newlines). If the
            # chunk repeats the reply's beginning, stop clean rather
            # than duplicating it.
            def _norm(t):
                return " ".join(t.replace("\\n", "\n").split())
            norm_text, norm_chunk = _norm(text), _norm(chunk)
            lcp = 0
            for a, b in zip(norm_text, norm_chunk):
                if a != b:
                    break
                lcp += 1
            if lcp >= 20:
                chunk = ""
            if not chunk:
                stopped = "empty_iteration"
                break
            joiner = " " if (text and chunk[0].isalnum()
                             and (text[-1].isalnum()
                                  or text[-1] in ".!?")) else ""
            text = text + joiner + chunk
            if finish != "length":
                stopped = "completed"
                break
    info = {"enabled": bool(loop["enabled"] and max_iterations > 1),
            "mode": mode, "iterations": iterations,
            "max_iterations": max_iterations, "stopped_reason": stopped}
    return text, _aggregate_telemetry(teles), finish, info, trimmed_total


WEB_UI = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ferrous Local</title>
<style>
:root{color-scheme:dark;--bg:#0b0f14;--panel:#121922;--panel2:#182231;--text:#edf3f8;--muted:#93a4b5;--accent:#ff7a59;--accent2:#ffb199;--line:#263446;--user:#243b55;--err:#ff8f8f}
*{box-sizing:border-box}body{margin:0;font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;background:radial-gradient(900px 500px at 80% -10%,#26364d 0,transparent 60%),var(--bg);color:var(--text);height:100dvh;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:14px;padding:16px 20px;border-bottom:1px solid var(--line);background:rgba(11,15,20,.82);backdrop-filter:blur(12px)}
.logo{width:40px;height:40px;border-radius:13px;display:grid;place-items:center;background:linear-gradient(135deg,var(--accent),#c63d68);font-weight:900;font-size:20px;box-shadow:0 8px 24px rgba(255,122,89,.25)}
h1{font-size:19px;margin:0;letter-spacing:.2px}.sub{color:var(--muted);font-size:13px;margin-top:2px;display:flex;align-items:center;gap:7px}
.dot{width:8px;height:8px;border-radius:50%;background:#f4c542;display:inline-block}.dot.ok{background:#42d392}.dot.bad{background:#ff6b6b}
.spacer{flex:1}button{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--line);border-radius:11px;padding:9px 13px;cursor:pointer}button:hover{border-color:#3a5068}button:disabled{opacity:.5;cursor:wait}
main{flex:1;overflow-y:auto;padding:24px 18px}.wrap{max-width:880px;margin:0 auto}
.empty{text-align:center;color:var(--muted);padding:10vh 20px}.empty h2{color:var(--text);font-size:30px;margin:0 0 10px}.empty p{line-height:1.6}
.msg{display:flex;margin:14px 0}.msg.user{justify-content:flex-end}.bubble{max-width:min(760px,88%);padding:13px 16px;border-radius:18px;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere;background:var(--panel);border:1px solid var(--line);border-bottom-left-radius:6px}
.user .bubble{background:var(--user);border-color:#315273;border-bottom-left-radius:18px;border-bottom-right-radius:6px}
.meta{font-size:12px;color:var(--muted);margin-top:7px}.error .bubble{border-color:#6b3038;color:var(--err)}
footer{border-top:1px solid var(--line);background:rgba(11,15,20,.9);padding:14px 18px 18px}.composer{max-width:880px;margin:0 auto}
details{margin-bottom:10px;color:var(--muted)}summary{cursor:pointer;font-size:13px;padding:4px 0}.settings{display:grid;grid-template-columns:1fr 150px 150px;gap:12px;margin-top:10px}
label{font-size:12px;color:var(--muted);display:block}select{width:100%;margin-top:6px;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:11px;padding:10px 12px;font:inherit}input[type=checkbox]{width:auto;margin:0 7px 0 0;accent-color:var(--accent);transform:scale(1.25)}input,textarea{width:100%;margin-top:6px;background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:11px;padding:10px 12px;font:inherit;outline:none}input:focus,textarea:focus{border-color:var(--accent)}
.row{display:flex;gap:10px;align-items:flex-end}.row textarea{resize:none;min-height:52px;max-height:160px;margin:0}
#send{background:linear-gradient(135deg,var(--accent),#d94f70);border:0;font-weight:800;padding:14px 20px;border-radius:14px;min-width:92px}
.hint{color:var(--muted);font-size:12px;margin-top:8px;text-align:center}.typing{color:var(--muted)}
.stats{max-width:880px;margin:12px auto 0;display:grid;grid-template-columns:repeat(6,1fr);gap:8px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:9px 10px;min-width:0}
.stat b{display:block;font-size:16px;line-height:1.15;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat span{display:block;color:var(--muted);font-size:11px;margin-top:3px;text-transform:uppercase;letter-spacing:.06em}
.stat.live b{color:var(--accent2)}
.speedbar{height:5px;background:#0d141d;border-radius:99px;overflow:hidden;margin-top:7px}.speedbar i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--accent),#42d392);border-radius:99px;transition:width .35s ease}
@media(max-width:680px){.stats{grid-template-columns:repeat(3,1fr)}}
@media(max-width:680px){header{padding:13px 14px}.settings{grid-template-columns:1fr 1fr}.settings label:first-child{grid-column:1/-1}main{padding:16px 12px}.bubble{max-width:94%}#send{min-width:76px;padding:14px 12px}}
</style>
</head>
<body>
<header>
  <div class="logo">F</div>
  <div><h1>Ferrous Local</h1><div class="sub"><span id="dot" class="dot"></span><span id="status">Checking local API…</span></div></div>
  <div class="spacer"></div><button id="clear" type="button">Clear</button>
</header>
<main id="main"><div class="wrap" id="chat">
  <section class="empty" id="empty"><h2>Chat with your local model</h2><p>Runs on this machine through FerrousLLM. The model reloads for each reply, so the first tokens can take a few seconds.</p></section>
</div></main>
<footer><div class="composer">
  <details>
    <summary>Settings — best preset loaded</summary>
    <div class="settings">
      <label>System prompt<input id="system" value="Be clear, accurate and concise. Finish every section; if the topic is large, cover it briefly rather than cutting off mid-thought. Do not invent terms, numbers or citations." placeholder="Optional — clear it for no system prompt"></label>
      <label>Temperature <span id="tempVal">0.7</span><input id="temp" type="range" min="0" max="2" step="0.1" value="0.7"></label>
      <label>Max tokens<input id="maxtok" type="number" min="16" max="4096" step="128" value="2048"></label>
      <label>API key (only if configured)<input id="apikey" type="password" autocomplete="off" placeholder="Kept in memory only"></label>
      <label><input id="loopEnabled" type="checkbox">Loop mode — model checks / continues its own reply</label>
      <label>Loop type<select id="loopMode"><option value="refine">Refine — review &amp; improve draft</option><option value="continue">Continue — finish truncated replies</option></select></label>
      <label>Loop passes (max)<input id="loopIters" type="number" min="2" max="8" step="1" value="2"></label>
      <div><button id="resetSettings" type="button">Clear settings to default</button><div class="hint" style="text-align:left">Best preset: temp 0.7 · 2048 tokens · loop off (×2 if enabled)</div></div>
    </div>
  </details>
  <form class="row" id="form">
    <textarea id="input" rows="2" placeholder="Message Ferrous…" aria-label="Message"></textarea>
    <button id="send" type="submit">Send</button>
  </form>
  <div class="hint">Enter to send · Shift+Enter for a new line · Local network only</div>
  <section class="stats" aria-label="Generation speed statistics">
    <div class="stat live"><b id="stStatus">Idle</b><span>Status</span><div class="speedbar"><i id="speedFill"></i></div></div>
    <div class="stat"><b id="stDecode">—</b><span>Write speed tok/s</span></div>
    <div class="stat"><b id="stChars">—</b><span>Chars / sec</span></div>
    <div class="stat"><b id="stWords">—</b><span>Words / min</span></div>
    <div class="stat"><b id="stTime">—</b><span>Elapsed / total</span></div>
    <div class="stat"><b id="stTokens">—</b><span>Tokens in → out</span></div>
    <div class="stat"><b id="stPrompt">—</b><span>Prompt tok/s</span></div>
    <div class="stat"><b id="stAvg">—</b><span>Average tok/s</span></div>
    <div class="stat"><b id="stBest">—</b><span>Best tok/s</span></div>
    <div class="stat"><b id="stLoad">—</b><span>Load + prompt</span></div>
    <div class="stat"><b id="stTotal">—</b><span>Total tokens</span></div>
    <div class="stat"><b id="stRuns">0</b><span>Replies checked</span></div>
  </section>
</div></footer>
<script>
"use strict";
const $=id=>document.getElementById(id);
const chat=$("chat"),main=$("main"),input=$("input"),send=$("send");
let history=[],busy=false,model="ferrous-local",speedRuns=[],controller=null;
function scroll(){main.scrollTop=main.scrollHeight}
function add(role,text,meta=""){
  const empty=$("empty"); if(empty)empty.remove();
  const row=document.createElement("div"); row.className="msg "+role;
  const bubble=document.createElement("div"); bubble.className="bubble"; bubble.textContent=text;
  if(meta){const m=document.createElement("div");m.className="meta";m.textContent=meta;bubble.appendChild(m)}
  row.appendChild(bubble);chat.appendChild(row);scroll();return bubble;
}
function fmt(n,d=1){return n==null||!isFinite(n)?"—":Number(n).toFixed(d)}
function setStats(o){
  if(o.status!=null)$("stStatus").textContent=o.status;
  if(o.decode!=null){$("stDecode").textContent=fmt(o.decode,1);$("speedFill").style.width=Math.min(100,o.decode/1.5)+"%";}
  if(o.chars!=null)$("stChars").textContent=fmt(o.chars,0);
  if(o.words!=null)$("stWords").textContent=fmt(o.words,0);
  if(o.time!=null)$("stTime").textContent=o.time;
  if(o.tokens!=null)$("stTokens").textContent=o.tokens;
  if(o.prompt!=null)$("stPrompt").textContent=fmt(o.prompt,1);
  if(o.load!=null)$("stLoad").textContent=o.load;
}
async function checkHealth(){
  try{
    const r=await fetch("/health",{cache:"no-store"}); if(!r.ok)throw new Error(r.status);
    const d=await r.json(); model=d.model||model;
    $("dot").className="dot ok"; $("status").textContent=model+" · online";
  }catch(e){$("dot").className="dot bad";$("status").textContent="API offline";}
}
const DEFAULT_SETTINGS={system:"Be clear, accurate and concise. Finish every section; if the topic is large, cover it briefly rather than cutting off mid-thought. Do not invent terms, numbers or citations.",temperature:0.7,maxTokens:2048,apiKey:"",loopEnabled:false,loopMode:"refine",loopIters:2};
function updateTempLabel(){const t=Number($("temp").value);$("tempVal").textContent=t.toFixed(1)+(t>1.2?" — wild, expect nonsense":"")}
function applyDefaultSettings(){$("system").value=DEFAULT_SETTINGS.system;$("temp").value=DEFAULT_SETTINGS.temperature;$("maxtok").value=DEFAULT_SETTINGS.maxTokens;$("apikey").value=DEFAULT_SETTINGS.apiKey;$("loopEnabled").checked=DEFAULT_SETTINGS.loopEnabled;$("loopMode").value=DEFAULT_SETTINGS.loopMode;$("loopIters").value=DEFAULT_SETTINGS.loopIters;updateTempLabel()}
$("temp").addEventListener("input",updateTempLabel);
$("resetSettings").addEventListener("click",()=>{applyDefaultSettings();input.focus()});
applyDefaultSettings();
$("clear").addEventListener("click",()=>{if(busy)return;history=[];chat.innerHTML='<section class="empty" id="empty"><h2>Chat with your local model</h2><p>New conversation started.</p></section>';input.focus()});
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("form").requestSubmit()}});
send.addEventListener("click",e=>{if(busy&&controller){e.preventDefault();controller.abort()}});
$("form").addEventListener("submit",async e=>{
  e.preventDefault(); const text=input.value.trim(); if(!text||busy)return;
  const loopOn=$("loopEnabled").checked;
  busy=true;send.textContent="Stop";input.value="";controller=new AbortController();
  add("user",text); history.push({role:"user",content:text});
  const pending=add("assistant",loopOn?"Looping…":"Thinking…"); pending.classList.add("typing");
  const started=performance.now();
  setStats({status:loopOn?"Looping…":"Writing…",time:"0.0s"});
  const timer=setInterval(()=>{const el=(performance.now()-started)/1000;pending.textContent=(loopOn?"Looping… ":"Thinking… ")+el.toFixed(1)+"s";setStats({time:el.toFixed(1)+"s"})},100);
  try{
    const messages=[];
    const system=$("system").value.trim(); if(system)messages.push({role:"system",content:system});
    messages.push(...history.slice(-20));
    const headers={"Content-Type":"application/json"};
    const key=$("apikey").value.trim(); if(key)headers.Authorization="Bearer "+key;
    const payload={model,messages,temperature:Number($("temp").value),
      max_tokens:Math.max(16,Math.min(4096,Number($("maxtok").value)||2048))};
    if(loopOn)payload.loop={mode:$("loopMode").value,
      max_iterations:Math.max(2,Math.min(8,Number($("loopIters").value)||2))};
    const r=await fetch("/v1/chat/completions",{method:"POST",headers,
      signal:controller.signal,body:JSON.stringify(payload)});
    const d=await r.json().catch(()=>({}));
    if(!r.ok)throw new Error((d.error&&d.error.message)||("HTTP "+r.status));
    const reply=(d.choices&&d.choices[0]&&d.choices[0].message&&d.choices[0].message.content)||"";
    if(!reply)throw new Error("The model returned an empty reply. Try more max tokens.");
    history.push({role:"assistant",content:reply});
    pending.classList.remove("typing"); pending.textContent=reply;
    const f=d.ferrous||{},u=d.usage||{};
    const elapsed=(performance.now()-started)/1000;
    const decodeS=f.decode_ms?f.decode_ms/1000:null;
    const chars=f.output_chars!=null?f.output_chars:reply.length;
    const words=f.output_words!=null?f.output_words:reply.trim().split(/\s+/).filter(Boolean).length;
    const charsSec=decodeS?chars/decodeS:chars/elapsed;
    const wordsMin=decodeS?words/decodeS*60:words/elapsed*60;
    if(f.decode_tok_s!=null)speedRuns.push(f.decode_tok_s);
    const avg=speedRuns.length?speedRuns.reduce((a,b)=>a+b,0)/speedRuns.length:null;
    const best=speedRuns.length?Math.max(...speedRuns):null;
    const loadS=f.latency_s!=null&&decodeS?Math.max(0,f.latency_s-decodeS):null;
    setStats({status:"Done",decode:f.decode_tok_s,chars:charsSec,words:wordsMin,
      time:fmt(f.latency_s!=null?f.latency_s:elapsed,2)+"s",
      tokens:(u.prompt_tokens||0)+" → "+(u.completion_tokens||0),
      prompt:f.prompt_tok_s,load:loadS!=null?fmt(loadS,2)+"s":"—"});
    $("stAvg").textContent=fmt(avg,1);$("stBest").textContent=fmt(best,1);
    $("stTotal").textContent=u.total_tokens||"—";$("stRuns").textContent=speedRuns.length;
    const bits=[];
    if(f.decode_tok_s!=null)bits.push(fmt(f.decode_tok_s,1)+" tok/s write speed");
    bits.push(fmt(charsSec,0)+" chars/s",fmt(wordsMin,0)+" words/min");
    if(f.prompt_tok_s!=null)bits.push(fmt(f.prompt_tok_s,1)+" tok/s prompt");
    if(f.latency_s!=null)bits.push(fmt(f.latency_s,2)+"s total");
    if(f.loop&&f.loop.enabled)bits.push("loop "+f.loop.mode+" ×"+f.loop.iterations+" ("+f.loop.stopped_reason+")");
    if(u.total_tokens)bits.push(u.total_tokens+" tokens");
    const m=document.createElement("div");m.className="meta";m.textContent=bits.join(" · ");pending.appendChild(m);
  }catch(err){
    history.pop();
    pending.classList.remove("typing");
    if(err.name==="AbortError"){
      pending.textContent="Stopped. The server may finish the current pass in the background.";
      setStats({status:"Stopped"});
    }else{
      pending.parentElement.classList.add("error");
      pending.textContent="Error: "+err.message;setStats({status:"Error"});
    }
  }finally{
    clearInterval(timer);busy=false;controller=null;send.textContent="Send";scroll();input.focus();
  }
});
checkHealth(); setInterval(checkHealth,30000); input.focus();
</script>
</body>
</html>
"""



class Handler(BaseHTTPRequestHandler):
    server_version = "ferrous-api/0.2"
    protocol_version = "HTTP/1.1"
    timeout = 60  # seconds; bounds slow/stalled request bodies

    def log_message(self, fmt, *args):  # keep logs terse
        print(f"{self.address_string()} {fmt % args}", flush=True)

    @property
    def _path(self):
        path = urlparse(self.path).path
        if len(path) > 1:
            path = path.rstrip("/") or "/"
        return path

    def _send_json(self, code, obj, extra_headers=None):
        body = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_html(self, html):
        body = html.encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; connect-src 'self'; "
                "img-src data:; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error(self, code, message, param=None, err_code=None,
                    err_type="invalid_request_error", extra_headers=None):
        self._send_json(code, {"error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": err_code,
        }}, extra_headers=extra_headers)

    def _authorised(self):
        if not API_KEY:
            return True
        supplied = self.headers.get("Authorization", "")
        parts = supplied.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return hmac.compare_digest(parts[1].strip(), API_KEY)

    def _require_auth(self):
        if self._authorised():
            return True
        self._send_error(401, "unauthorised", err_code="unauthorised",
                         err_type="authentication_error",
                         extra_headers={"WWW-Authenticate": "Bearer"})
        return False

    def do_GET(self):
        path = self._path
        if path in ("/", "/index.html"):
            self._send_html(WEB_UI)
        elif path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_NAME,
                "uptime_s": round(time.time() - STARTED, 1),
            })
        elif path == "/v1/models" or path.startswith("/v1/models/"):
            if not self._require_auth():
                return
            model_obj = {
                "id": MODEL_NAME, "object": "model",
                "created": int(STARTED), "owned_by": "ferrous-api",
            }
            if path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [model_obj]})
            elif path == f"/v1/models/{MODEL_NAME}":
                self._send_json(200, model_obj)
            else:
                self._send_error(404, "model not found",
                                 err_code="model_not_found")
        else:
            self._send_error(404, "not found", err_code="not_found")

    def do_HEAD(self):
        if self._path in ("/", "/index.html"):
            self._send_html(WEB_UI)
        elif self._path == "/health":  # unauthenticated, like GET /health
            self._send_json(200, {"status": "ok", "model": MODEL_NAME})
        elif self._path == "/v1/models" or self._path.startswith("/v1/models/"):
            if not self._require_auth():
                return
            if self._path in ("/v1/models", f"/v1/models/{MODEL_NAME}"):
                self._send_json(200, {"object": "list", "data": []})
            else:
                self._send_error(404, "model not found",
                                 err_code="model_not_found")
        else:
            self._send_error(404, "not found", err_code="not_found")

    def _method_not_allowed(self):
        self._send_error(405, "method not allowed",
                         err_code="method_not_allowed",
                         extra_headers={"Allow": "GET, HEAD, POST"})

    do_PUT = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_OPTIONS = _method_not_allowed

    def do_POST(self):
        self.close_connection = True  # until the body has been consumed
        if self._path != "/v1/chat/completions":
            return self._send_error(404, "not found", err_code="not_found")
        if not self._require_auth():
            return

        content_type = self.headers.get("Content-Type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            return self._send_error(
                415, "Content-Type must be application/json",
                err_code="unsupported_media_type")

        if self.headers.get("Transfer-Encoding"):
            return self._send_error(
                400, "chunked transfer encoding is not supported",
                err_code="unsupported_transfer_encoding")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return self._send_error(
                411, "Content-Length is required",
                err_code="length_required")
        try:
            if not re.fullmatch(r"\d+", raw_length.strip()):
                raise ValueError
            length = int(raw_length)
        except ValueError:
            return self._send_error(
                400, "invalid Content-Length", err_code="invalid_content_length")
        if length > MAX_BODY_BYTES:
            # Drain modest oversize bodies so the 413 reliably reaches
            # clients that send the whole body before reading a response.
            if length <= 8 * MAX_BODY_BYTES:
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            self.close_connection = True
            return self._send_error(
                413, f"request body exceeds {MAX_BODY_BYTES} bytes",
                err_code="request_too_large")
        try:
            body = self.rfile.read(length) if length else b""
            if len(body) != length:
                return self._send_error(
                    400, "request body was truncated", err_code="truncated_body")
            req = json.loads(body.decode("utf-8")) if body else None
            self.close_connection = False
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._send_error(
                400, "invalid JSON body", err_code="invalid_json")

        try:
            opts = validate_request(req)
        except ValidationError as exc:
            return self._send_error(exc.status, str(exc), param=exc.param,
                                    err_code=exc.code)

        t0 = time.time()
        try:
            text, tele, finish_reason, loop_info, trimmed_total = \
                generate_loop(opts)
        except subprocess.TimeoutExpired:
            return self._send_error(
                504, "generation timed out", err_code="generation_timeout",
                err_type="server_error")
        except ContextLengthError as exc:
            return self._send_error(
                400, str(exc), param="messages",
                err_code="context_length_exceeded")
        except EmptyCompletionError:
            return self._send_error(
                502, "model returned an empty completion",
                err_code="empty_completion", err_type="server_error")
        except BusyError:
            return self._send_error(
                503, "another generation is still running; retry shortly",
                err_code="busy", err_type="server_error",
                extra_headers={"Retry-After": "5"})
        except Exception as exc:  # detail stays in the local log only
            print(f"error: {exc}", flush=True)
            return self._send_error(
                500, "generation failed", err_code="generation_failed",
                err_type="server_error")
        latency = round(time.time() - t0, 3)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        prompt_tokens = tele.get("prompt_tokens", 0)
        completion_tokens = tele.get("completion_tokens", 0)
        if not text and completion_tokens == 0:
            return self._send_error(
                502, "model returned an empty completion",
                err_code="empty_completion", err_type="server_error")
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if opts["stream"]:
            return self._send_stream(
                completion_id, text, finish_reason,
                usage if opts.get("include_usage") else None)
        self._send_json(200, {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": usage,
            "ferrous": {
                "latency_s": latency,
                "decode_tok_s": tele.get("decode_tok_s"),
                "prompt_tok_s": tele.get("prompt_tok_s"),
                "prompt_eval_ms": tele.get("prompt_eval_ms"),
                "decode_ms": tele.get("decode_ms"),
                "output_chars": len(text),
                "output_words": len(text.split()),
                "trimmed_messages": trimmed_total,
                "loop": loop_info,
                "ctx": CTX,
            },
        })

    def _send_stream(self, completion_id, text, finish_reason="stop", usage=None):
        """SSE response: generation already finished, emit as chunks."""
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            created = int(time.time())
            chunks = [
                {"role": "assistant", "content": ""},
                {"content": text},
            ]
            for delta in chunks:
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_NAME,
                    "choices": [{
                        "index": 0, "delta": delta, "finish_reason": None,
                    }],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            done = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_NAME,
                "choices": [{
                    "index": 0, "delta": {}, "finish_reason": finish_reason,
                }],
            }
            self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
            if usage is not None:
                usage_chunk = {
                    "id": completion_id, "object": "chat.completion.chunk",
                    "created": created, "model": MODEL_NAME,
                    "choices": [], "usage": usage,
                }
                self.wfile.write(
                    f"data: {json.dumps(usage_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    if _CONFIG_ERROR:
        raise SystemExit(f"configuration error: {_CONFIG_ERROR}")
    if not BIN or not os.path.isfile(BIN) or not os.access(BIN, os.X_OK):
        raise SystemExit(
            "FERROUS_BIN must point at an executable ferrous-llm binary")
    if not MODEL_PATH or not os.path.isfile(MODEL_PATH):
        raise SystemExit("FERROUS_MODEL must point at a GGUF model file")
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"ferrous-api listening on http://{HOST}:{PORT} "
          f"model={MODEL_NAME}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
