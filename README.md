# ferrous-api

A small OpenAI-compatible HTTP wrapper around the
[FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm) CLI, which
is terminal-only and has no server mode. Pure Python standard library,
no dependencies.

## Endpoints

| Method | Path                    | Notes                                  |
|--------|-------------------------|----------------------------------------|
| GET    | `/`                     | local web chat interface               |
| GET    | `/health`               | status, model name, uptime             |
| GET    | `/v1/models`            | single configured model                |
| POST   | `/v1/chat/completions`  | OpenAI-style; `stream: true` supported |

Each chat request runs one `ferrous-llm run` invocation, so the model
reloads per request (a few seconds). Requests are serialised — only one
generation uses the GPU at a time. Responses include the usual OpenAI
fields plus a `ferrous` block with `latency_s` and `decode_tok_s`
parsed from the CLI telemetry.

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
sum every pass. The response reports `ferrous.loop`
(`enabled`, `mode`, `iterations`, `max_iterations`,
`stopped_reason`). In the web UI, **Stop** aborts waiting for a reply;
the server may still finish the current pass in the background.

## Configuration

All configuration is via environment variables; nothing machine-specific
is hard-coded. Copy `env.example` to your config location, fill in your
own paths, and keep the real file out of version control.

| Variable            | Default          | Meaning                              |
|---------------------|------------------|--------------------------------------|
| `FERROUS_BIN`       | *(required)*     | path to the `ferrous-llm` binary     |
| `FERROUS_MODEL`     | *(required)*     | path to a GGUF model file            |
| `FERROUS_HOST`      | `127.0.0.1`      | bind address                         |
| `FERROUS_PORT`      | `11436`          | bind port                            |
| `FERROUS_MODEL_NAME`| `ferrous-local`  | name reported via the API            |
| `FERROUS_CTX`       | `8192`           | context length (prompt + reply)      |
| `FERROUS_THREADS`   | `0` (auto)       | CPU worker threads                   |
| `FERROUS_TIMEOUT`   | `300`            | generation timeout sec, `0`=none     |
| `FERROUS_LOCK_WAIT` | `5`              | seconds to wait for GPU before 503   |
| `FERROUS_API_KEY`   | *(unset)*        | if set, require a Bearer token       |
| `FERROUS_THINK`     | `0`              | `1` to allow `<think>` blocks        |
| `FERROUS_SYSTEM_PROMPT` | *(unset)*    | default system prompt, only when a request has no system/developer message |

Generation defaults when a request omits them: `temperature` **0.7**,
`max_tokens` **2048** (at most half of a small `FERROUS_CTX`), hard cap
**4096**. The web UI pre-fills the same temperature/max-tokens and a
concise system prompt ("Be clear, accurate and concise…"), loop mode
off (refine ×2 if enabled — controlled tests found extra passes gave
no quality gain on the test model) — high
temperatures (e.g. 2.0) make small models invent terms and ramble into
the token cap, so the UI flags anything above 1.2 as wild. The
**Clear settings to default** button in Settings restores this best
preset (and clears any API key typed into the UI).

To expose it on your LAN only, set `FERROUS_HOST` to the machine's LAN
address (not `0.0.0.0` unless you mean every interface), and consider
setting `FERROUS_API_KEY`. There is no TLS; do not expose this to the
internet.

## Run

```sh
cp env.example ~/.config/ferrous-api/env   # then edit paths
./scripts/start.sh
# Web interface: http://127.0.0.1:11436/
curl http://127.0.0.1:11436/health
curl http://127.0.0.1:11436/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":64}'
./scripts/stop.sh
```

`start.sh` loads `~/.config/ferrous-api/env` if present (override with
`FERROUS_ENV_FILE`), runs the server in the background, and writes a
pidfile + log under `~/.local/state/ferrous-api/`.

## Tests

```sh
python3 -m unittest discover -s tests
```

Note: the FerrousLLM CLI receives the prompt as a `--prompt` argv
element, so prompt text is visible to local users via `ps`/`/proc`.
Prompts are capped at 32,000 characters. Streaming emits the completed
reply as SSE chunks (not incremental tokens); `stream_options.include_usage`
is supported.

Tests mock the generation call, so no GPU or model is needed. They cover
request validation (message/content-part shapes, numeric ranges and types,
unsupported parameters), body-size and content-type limits, auth, streaming,
and error responses. Invalid requests return OpenAI-style JSON errors with
HTTP 400/401/404/405/411/413/415 as appropriate; generation failures return
a generic 500 without leaking local paths or CLI stderr.

## Licence

MIT — see `LICENSE`. FerrousLLM itself is Apache-2.0; this wrapper only
invokes its binary.

Prompt and reply share the context window. When chat history would
overflow it, the oldest non-system turns are trimmed automatically
(`ferrous.trimmed_messages` in the response); a single oversized
message returns `400 context_length_exceeded` instead of failing.
