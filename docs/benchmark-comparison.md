# Benchmark comparison — 2027-01-01

How this Ferrous setup compares with llama.cpp / Ollama locally, and with
the online `llama-bench` numbers people usually quote.

## Short answer

We are not running llama.cpp as the engine here — FerrousLLM is the
engine, and this repo is its HTTP API + web UI wrapper. That is fine:
decode tok/s is comparable **only** when model, quantisation, context
depth and prompt are the same. Comparing our tok/s on one model against
a leaderboard tok/s on a different model proves nothing.

## Measured locally, same model (the fair comparison)

Hardware: Lenovo Legion laptop, RTX 3060 Laptop 6 GB, 13 GB RAM.
Model: LFM2.5-8B-A1B Q6_K GGUF (6.48 GiB MoE), context 1024,
128 output tokens, temperature 0, same prompt in every engine.

| Engine | Decode tok/s | Notes |
|---|---:|---|
| FerrousLLM v0.4.1 | 84.2 / 136.4 / 142.5 (avg **121.0**) | Load + prewarm ~4.0 s; 5.33 GB VRAM; 99.2% expert VRAM hit when warm |
| llama.cpp (CUDA, tuned) | **97.8** | Full offload OOM; best was `--n-cpu-moe 7` |
| Ollama (same GGUF) | 72.6 / 69.8 / 69.0 (avg **~70.5**) | Cold load 11.6 s |

So on this laptop and model, Ferrous averaged about **+23% vs tuned
llama.cpp** and **+73% vs Ollama**.

Caveat: the repeated prompt warms Ferrous's expert cache, which flatters
runs 2–3. The cold first run (84.2 tok/s) still beat Ollama and was in
the same range as tuned llama.cpp.

Later runs through this wrapper's web UI (context 8192, longer replies)
measured 97.8–118.9 decode tok/s, consistent with the bench above once
model reload per request (~4 s) is accounted for.

## Online numbers people use

- Upstream FerrousLLM's own `BENCHMARKS_V2` (RTX 3050 4 GB, same
  LFM2.5-8B-A1B model): Ferrous ~34 tok/s, tuned llama.cpp ~34.8 tok/s
  (a tie), Ollama ~13.6 tok/s. Source:
  https://github.com/rohitrppatil9188/ferrous-llm
- Community `llama-bench` datasets quote standardised runs
  (`-fa 1 -ngl 99 -r 3`, `pp512` prompt processing and `tg128` text
  generation at context depths 0 / 4K / 16K), e.g.
  https://huggingface.co/datasets/m904/open-local-ai-hardware and
  https://localaiprices.com/benchmarks/ — useful for GPU-vs-GPU
  ladders on a fixed model (commonly Llama-2 7B Q4_0), not for
  comparing against a different model on different hardware.

## How to read tok/s honestly

1. Same model + quant + context depth, or it is not a comparison.
2. Separate prompt processing (pp) from generation (tg/decode).
3. Note cold vs warm cache, and model reload time per request.
4. Note what does not fit: full offload OOM vs partial CPU offload
   changes everything on a 6 GB card.

## Verdict

Ferrous is a good fast worker on this 6 GB laptop for supported MoE
GGUF models. It is not a drop-in llama.cpp replacement for every model,
and leaderboard `llama-bench` figures should be read as GPU ladders,
not as a score to beat with a different model.
