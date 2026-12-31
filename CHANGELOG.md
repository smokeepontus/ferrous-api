# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/) once 1.0 ships;
until then, `main` is the release.

## [Unreleased]

### Added

- Professional repository polish: CI workflow (Python 3.9–3.13, mocked
  tests), contributing/security/code-of-conduct docs, issue and pull
  request templates, editorconfig, and a fuller README (features,
  quickstart, client example, architecture, benchmarks with caveats,
  limitations, roadmap).

## [0.1.0] - 2027-01-01

First public version.

### Added

- OpenAI-compatible `POST /v1/chat/completions` (streaming and
  non-streaming), `GET /v1/models`, `GET /health`.
- Local web chat UI with live speed stats (write tok/s, chars/sec,
  words/min, prompt tok/s, session average/best), best-settings preset
  and clear-to-default button.
- Loop mode: refine/continue passes via API `loop` field and UI
  settings, with summed usage/telemetry.
- Strict request validation with OpenAI-style JSON errors; generic
  500s that never leak local paths or CLI stderr.
- Optional Bearer shared key, context trimming, serialised GPU access
  with fast `503` when busy.
- Sensible generation defaults: temperature 0.7, `max_tokens` 2048
  (hard cap 4096), concise default system prompt.
- 40 mocked unit tests — no GPU or model required.
- Measured docs: benchmark comparison vs llama.cpp/Ollama and loop
  test results vs an internally-looping model (see `docs/`).
