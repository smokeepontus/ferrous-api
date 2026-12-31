# Security policy

## Supported versions

Pre-1.0 project: only the latest `main` is supported. Fixes land on
`main`; there are no backported release branches.

## Reporting a vulnerability

Please report security issues privately via GitHub's private
vulnerability reporting on this repository (Security tab → Report a
vulnerability), not as a public issue. Include a minimal repro and the
impact you see. You'll get an acknowledgement as soon as practical;
please allow time for a fix before public disclosure.

Scope is this wrapper only. Vulnerabilities in FerrousLLM itself belong
upstream at https://github.com/rohitrppatil9188/ferrous-llm.

## Known, by-design limits (not vulnerabilities)

These are documented trade-offs of a local tool — please don't report
them as findings, but do keep them in mind when deploying:

- **No TLS.** Bind to localhost or a trusted LAN only. Never expose
  this server to the internet; use a reverse proxy if you need TLS.
- **Optional shared key only.** `FERROUS_API_KEY` is a single Bearer
  secret — no per-user accounts, rate limiting or isolation.
- **Prompt visible in argv.** The FerrousLLM CLI takes the prompt as a
  `--prompt` argument, visible to local users via `ps`/`/proc`.
- **Serialised generation.** One request uses the GPU at a time; busy
  requests receive `503` after a short wait.
