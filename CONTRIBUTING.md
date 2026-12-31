# Contributing

Thanks for helping improve ferrous-api. It is a small project with a
deliberately narrow scope: a single-file, standard-library-only wrapper
that gives FerrousLLM an OpenAI-compatible HTTP API and a local web UI.

## Ground rules

- **Standard library only.** No new runtime dependencies, ever. If a
  feature needs a package, it belongs in a fork or a separate tool.
- **Single file.** `ferrous_api.py` stays one file unless a change is
  discussed in an issue first.
- **Honest claims.** Benchmarks need method, hardware, model/quant and
  caveats. No "production-ready" language — this is a local/LAN tool.
- **Security posture stays explicit.** No TLS, optional shared key,
  prompt-in-argv: document limits, don't paper over them.

## Running the tests

No GPU, model or FerrousLLM binary needed — generation is mocked:

```sh
python3 -m unittest discover -s tests -v
```

CI runs the same suite on Python 3.9–3.13.

## Making a change

1. Open an issue first for anything large (new endpoints, behaviour
   changes, restructuring).
2. Add or update tests for behaviour changes — validation, errors and
   edge cases especially.
3. Update `README.md` if flags, endpoints or defaults change, and add a
   line to `CHANGELOG.md` under **Unreleased**.
4. Keep error responses generic: never leak local paths, CLI stderr or
   secrets.
5. Never commit a real env file, API key, model file or machine-specific
   path. `env.example` uses placeholders only.

## Reporting bugs

Use the bug report template and include: Python version, OS,
FerrousLLM version, model + quantisation, GPU, and a minimal repro
(curl command or UI steps). Redact prompts and keys from logs.

Security issues: see [`SECURITY.md`](SECURITY.md) — please don't open a
public issue for those.
