# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x (weights SHA-256 `b9b3a864…a3f0e0e7`) | yes |

## What is in scope

- The example in this repository (`examples/`).
- The published weights: tampering, a mismatch with the SHA-256 in [`CHANGELOG.md`](CHANGELOG.md), or a weights file on Hugging Face that is not `safetensors`.

The weights are in `safetensors` format, which does not execute code when loaded. No `trust_remote_code` is needed: the model is a standard `ModernBertModel` in `transformers`.

## How to report

Please do **not** open a public issue for a vulnerability. Use GitHub private vulnerability reporting:
[Security → Report a vulnerability](https://github.com/arsentev-ai/arslegal-india/security/advisories/new).

Include what you ran, what happened and, if possible, a minimal input. Fixes are released as a new patch version and listed in [`CHANGELOG.md`](CHANGELOG.md).

A wrong or missing decision in the search results is not a security issue: please use the [bug report](https://github.com/arsentev-ai/arslegal-india/issues/new?template=bug_report.yml) template.
