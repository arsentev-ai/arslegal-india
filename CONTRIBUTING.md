# Contributing

Thank you for helping. The most useful contributions, in order:

1. **Independent results.** Tested the model on your own searches?
   Open an [independent result](https://github.com/arsentev-ai/arslegal-india/issues/new?template=reproduction.yml) report.
   Matching and non-matching numbers are both welcome.
2. **Missed or wrong decisions and bugs** in loading or inference:
   [bug report](https://github.com/arsentev-ai/arslegal-india/issues/new?template=bug_report.yml)
   (what you ran, what you got, what you expected).
3. **Pull requests** for the example, documentation and integrations with search engines and vector databases.

## Pull requests

- Keep changes small and focused; one topic per PR.
- If a change affects a reported number, include the command and its full output.
- Do not change the pinned versions in `requirements.txt` without re-running `python examples/quickstart.py`.
- Do not add IL-PCR or IL-PCSR data to the repository: it is not redistributed here.
- Never include confidential case files or personal data of parties to a case.

## Versioning

[Semantic Versioning](https://semver.org/): new weights = minor or major version; documentation and tooling only = patch version.
Every release has a tag, a GitHub release and an entry in [`CHANGELOG.md`](CHANGELOG.md).

## Security

See [`SECURITY.md`](SECURITY.md). Please report vulnerabilities privately, not in public issues.
