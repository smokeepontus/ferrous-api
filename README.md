# ferrous-api

**A tiny OpenAI-compatible server and chat UI for
[FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm) — one file,
Python standard library only, no pip installs.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/smokeepontus/ferrous-api/actions/workflows/ci.yml/badge.svg)](https://github.com/smokeepontus/ferrous-api/actions/workflows/ci.yml)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](ferrous_api.py)
[![Single file](https://img.shields.io/badge/single%20file-ferrous__api.py-informational.svg)](ferrous_api.py)

FerrousLLM is a fast terminal-only inference engine with no server mode.
This wrapper gives it the two things it is missing: an
OpenAI-compatible HTTP API (chat-completions subset) so existing clients
can talk to it, and a local web chat interface with live tok/s stats.

> **What this is not:** not a model, not a production inference server,
> and not affiliated with OpenAI or the FerrousLLM project. It is a
> local/LAN tool. There is no TLS — do not expose it to the internet.

## Features

- **OpenAI-compatible chat completions** — `POST /v1/chat/completions`,
  streaming and non-streaming, plus `GET /v1/models` and `GET /health`
- **Local web chat UI** at `/` — multi-turn history, system prompt,
  temperature / max-tokens controls, best-settings preset with a
  clear-to-default button
- **Speed checker built in** — write speed (tok/s), chars/sec,
  words/min, prompt tok/s, load + prompt time, token counts, session
  average/best, shown under the composer and under every reply
- **Loop mode** — optional refine/continue passes in the API and UI
  (see [Loop mode](#loop-mode); measured results in
  [`docs/loop-test-results.md`](docs/loop-test-results.md))
- **Strict request validation** — types, ranges, message shapes and
  unsupported parameters are rejected with OpenAI-style JSON errors
  (400/401/404/405/411/413/415), never a crash or a leaked stack trace
- **Optional shared key** — set `FERROUS_API_KEY` to require a Bearer
  token (constant-time comparison)
- **Context trimming** — oldest non-system turns are dropped
  automatically when history would overflow the context window
- **Serialised GPU access** — one generation at a time; busy requests
  get a fast `503` instead of queueing behind a long generation
- **Zero dependencies** — pure Python standard library, one file
  ([`ferrous_api.py`](ferrous_api.py)); tests are mocked, so no GPU or
  model is needed to run them

## Requirements

- Python 3.9+
- [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm)
  installed and working (an NVIDIA GPU it supports — `sm_75` or newer)
- A GGUF model file FerrousLLM can run (MoE models are its strength)

No `pip install` step. The zero-dependencies claim is about Python
packages — FerrousLLM and a model are still required.

## Quickstart

```sh
git clone https://github.com/smokeepontus/ferrous-api.git
cd ferrous-api
mkdir -p ~/.config/ferrous-api
cp env.example ~/.config/ferrous-api/env   # then edit FERROUS_BIN / FERROUS_MODEL
./scripts/start.sh
```

Then open the web interface at <http://127.0.0.1:11436/> or call the API:

```sh
curl http://127.0.0.1:11436/health

curl http://127.0.0.1:11436/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":64}'
```

Stop it with `./scripts/stop.sh`. `start.sh` loads
`~/.config/ferrous-api/env` (override with `FERROUS_ENV_FILE`), runs the
server in the background, and writes a pidfile + log under
`~/.local/state/ferrous-api/`.

To reach it from other devices on your home network, set `FERROUS_HOST`
to the machine's LAN address (not `0.0.0.0` unless you mean every
interface), consider setting `FERROUS_API_KEY`, and allow the port
through the machine's firewall for your LAN subnet only.

### Python client

Any OpenAI client works — point it at the wrapper:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11436/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="ferrous-local",
    messages=[{"role": "user", "content": "Explain tides in two sentences."}],
)
print(reply.choices[0].message.content)
```

(If you set `FERROUS_API_KEY`, pass it as `api_key` instead.)

## Endpoints

| Method | Path                   | Notes                                  |
|--------|------------------------|----------------------------------------|
| GET    | `/`                    | local web chat interface               |
| GET    | `/health`              | status, model name, uptime             |
| GET    | `/v1/models`           | single configured model                |
| POST   | `/v1/chat/completions` | OpenAI-style; `stream: true` supported |

Responses carry the usual OpenAI fields plus a `ferrous` block with
`latency_s`, `decode_tok_s`, prompt speed and loop details parsed from
the CLI telemetry. Streaming emits the completed reply as SSE chunks
(not incremental tokens — FerrousLLM generates the full reply first);
`stream_options.include_usage` is supported.

Not supported: tool/function calling, vision, embeddings,
`/v1/completions`, batching. Unsupported parameters are rejected with a
clear `400` instead of being silently ignored.

## Configuration

All configuration is via environment variables; nothing machine-specific
is hard-coded. See [`env.example`](env.example) for the authoritative
list, and keep your real env file out of version control.

| Variable              | Default         | Meaning                              |
|-----------------------|-----------------|--------------------------------------|
| `FERROUS_BIN`         | *(required)*    | path to the `ferrous-llm` binary     |
| `FERROUS_MODEL`       | *(required)*    | path to a GGUF model file            |
| `FERROUS_HOST`        | `127.0.0.1`     | bind address                         |
| `FERROUS_PORT`        | `11436`         | bind port                            |
| `FERROUS_MODEL_NAME`  | `ferrous-local` | name reported via the API            |
| `FERROUS_CTX`         | `8192`          | context length (prompt + reply)      |
| `FERROUS_THREADS`     | `0` (auto)      | CPU worker threads                   |
| `FERROUS_TIMEOUT`     | `300`           | generation timeout sec, `0` = none   |
| `FERROUS_LOCK_WAIT`   | `5`             | seconds to wait for GPU before 503   |
| `FERROUS_API_KEY`     | *(unset)*       | if set, require a Bearer token       |
| `FERROUS_THINK`       | `0`             | `1` to allow `<think>` blocks        |
| `FERROUS_SYSTEM_PROMPT` | *(unset)*     | default system prompt, only when a request has no system/developer message |

Generation defaults when a request omits them: `temperature` **0.7**,
`max_tokens` **2048** (at most half of a small `FERROUS_CTX`), hard cap
**4096**. The web UI pre-fills the same preset and a concise system
prompt, loop mode off — high temperatures (e.g. 2.0) make small models
invent terms and ramble into the token cap, so the UI flags anything
above 1.2 as wild. The **Clear settings to default** button in Settings
restores the preset (and clears any API key typed into the UI).

## How it works

```text
client / web UI
      │  HTTP (OpenAI-style JSON)
      ▼
ferrous_api.py ── validate ──► GPU lock (one generation at a time)
      │                              │
      │                              ▼
      │                    ferrous-llm run  (subprocess, prompt via argv)
      │                              │
      └──── JSON / SSE ◄── parse reply + telemetry (tok/s, tokens)
```

Each chat request runs one `ferrous-llm run` invocation, so the model
reloads per request (a few seconds) — that is the price of wrapping a
terminal-only engine with no server mode. Prompt and reply share the
context window; when chat history would overflow it, the oldest
non-system turns are trimmed automatically (`ferrous.trimmed_messages`
in the response), and a single oversized message returns
`400 context_length_exceeded` instead of failing.

## Benchmarks

Measured on one machine — Lenovo Legion laptop, RTX 3060 Laptop 6 GB,
LFM2.5-8B-A1B Q6_K GGUF, same prompt in every engine:

| Engine                   | Decode tok/s |
|--------------------------|-------------:|
| FerrousLLM v0.4.1        | avg **121.0** |
| llama.cpp (CUDA, tuned)  | **97.8** |
| Ollama (same GGUF)       | avg **~70.5** |

Caveat, in the open: the repeated prompt warms FerrousLLM's expert
cache, which flatters later runs (cold first run: 84.2 tok/s). This is
a single-machine, single-model result, not a general claim. Full
method, caveats and how it compares with online `llama-bench` numbers:
[`docs/benchmark-comparison.md`](docs/benchmark-comparison.md).

## Loop mode

The model itself does not loop, so the wrapper can: enable **Loop
mode** in the web UI Settings, or send a non-standard `loop` field
(plain OpenAI clients simply omit it):

```json
{"messages":[{"role":"user","content":"Explain tides"}],
 "loop":{"mode":"refine","max_iterations":3}}
```

- `refine` (default): the model re-reads its own draft each pass,
  checking correctness/completeness and returning an improved complete
  answer. It stops early when the model signals `LOOP_DONE` or returns
  the draft unchanged. Refine passes run at temperature capped to 0.7.
- `continue`: if a reply hits the `max_tokens` cap, the wrapper
  automatically asks the model to continue where it stopped and
  concatenates the chunks, until it finishes or the pass cap is hit.

`"loop": true` means refine × 3; flat `loop_mode` /
`loop_max_iterations` fields also work. Passes are capped at 8, each
pass is a full model reload, and `usage` plus the `ferrous` telemetry
sum every pass. The response reports `ferrous.loop` (`enabled`, `mode`,
`iterations`, `max_iterations`, `stopped_reason`). In the web UI,
**Stop** aborts waiting for a reply; the server may still finish the
current pass in the background.

Honest result from controlled tests (loops 1–4 vs an internally-looping
model): extra refine passes gave **no quality gain** on the test model,
so loop mode defaults to off. Data:
[`docs/loop-test-results.md`](docs/loop-test-results.md).

## Security notes

- **No TLS.** Bind to localhost or your LAN only; never expose this to
  the internet. Put it behind a reverse proxy if you need TLS.
- The optional Bearer key is a shared secret, not user authentication —
  there is no rate limiting or multi-user isolation.
- The FerrousLLM CLI receives the prompt as a `--prompt` argv element,
  so prompt text is visible to local users via `ps`/`/proc`. Prompts are
  capped at 32,000 characters.
- Error responses are generic and never leak local paths or CLI stderr.

See [`SECURITY.md`](SECURITY.md) for how to report issues.

## Limitations

- Model reloads per request (~4 s) — no persistent engine process
- One generation at a time (serialised GPU access)
- Streaming is post-generation SSE chunks, not incremental tokens
- No tool calling, vision, embeddings or batching
- Single-file design: portability over modularity
- CI runs mocked tests only — no real GPU coverage

## Roadmap (ideas, no timeline)

- Persistent engine process if FerrousLLM gains a server mode
- Reverse-proxy / TLS deployment guide
- More OpenAI surface if upstream supports it (e.g. embeddings)
- Specialist routing across machines (hot model on one box, cold
  specialists on another, shared chat memory)

## Tests

```sh
python3 -m unittest discover -s tests
```

40 tests, mocked generation — no GPU or model needed. They cover
request validation (message/content-part shapes, numeric ranges and
types, unsupported parameters), body-size and content-type limits, auth,
streaming, loop mode and error responses. CI runs them on Python
3.9–3.12.

## Contributing

Issues and pull requests welcome — see
[`CONTRIBUTING.md`](CONTRIBUTING.md). Ground rules: standard library
only, no new runtime dependencies, tests for behaviour changes, and no
benchmark claims without method and caveats.

## Licence

MIT — see [`LICENSE`](LICENSE). FerrousLLM itself is Apache-2.0; this
wrapper only invokes its binary and is not a fork of it.
