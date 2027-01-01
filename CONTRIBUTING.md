# Contributing to Valen

[Quick feedback](https://github.com/Valen-Team/Valen/issues/new?template=feedback.yml) takes just a few words in English or Chinese. No PR needed. [Report a bug](https://github.com/Valen-Team/Valen/issues/new?template=bug_report.yml) · [Report security or privacy concerns privately](SECURITY.md)

[Browse available tasks](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22) or [propose a change](https://github.com/Valen-Team/Valen/issues/new?template=feature_request.yml). Before opening a PR, [start with an issue](#issue-first) and wait for scope approval and assignment.

[快速反馈](https://github.com/Valen-Team/Valen/issues/new?template=feedback.yml)写几句话即可，中英文均可，无需提交 PR。[报告故障](https://github.com/Valen-Team/Valen/issues/new?template=bug_report.yml) · [私下报告安全或隐私问题](SECURITY.md#简体中文)

[查看可认领任务](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22)，或[提出改动建议](https://github.com/Valen-Team/Valen/issues/new?template=feature_request.yml)。如要提交 PR，请[先提 Issue](#issue-first)，等维护者批准范围并分配给你。

## Choose the right repository

- Model, training, evaluation and inference code: this repository.
- Product guides and Cookbook pages live in [docs/site](docs/README.md). The [website repository](https://github.com/Valen-Team/valen-team.github.io) owns the layout, downloadable examples and published results.
- SDKs: [Python](https://github.com/Valen-Team/valen-sdk-python), [JavaScript](https://github.com/Valen-Team/valen-sdk-js), or [C++](https://github.com/Valen-Team/valen-sdk-cpp).

## Issue first

New PRs follow this process. PRs already open when it took effect follow the previous process.

1. **Find or open an issue.** Search [existing issues](https://github.com/Valen-Team/Valen/issues) first and add to a matching report.
2. **Agree on the scope.** A maintainer verifies the bug or reviews the use case and decides what change to accept. This includes model, training, evaluation and inference changes, datasets, benchmarks, performance improvements, refactors, tests, examples and documentation.
3. **Claim the work.** Once a maintainer marks the issue `ready for PR`, comment with the part you want to take and wait for assignment. If you already claimed a `good first issue`, use that issue. After two days without a PR or an update from the assignee, the work is open to others again.
4. **Open one focused PR.** Link the approved issue with `Closes #123`. Use `Refs #123` for an agreed part of a larger issue. Keep at most **two PRs awaiting review** at a time unless a maintainer agrees to more.

| Issue label | What happens next |
| --- | --- |
| `needs triage` | A maintainer reviews the report or proposal. |
| `needs reproduction` | Add a minimal example, failing test or redacted output. |
| `confirmed` | A maintainer verified the bug. Wait for agreement on the fix. |
| `ready for PR` | A maintainer approved the scope. You can claim the work. |
| `duplicate` or `wontfix` | Follow the linked issue or the maintainer's decision. |

GitHub Actions checks open PRs on a 15-minute schedule and whenever the backend protocol check is requested. Each PR description must link to an open issue in this repository marked `ready for PR` and assigned to the PR author. If none qualifies, the bot explains why and closes the PR. After approval, update the description and reopen the same PR.

Dependabot updates are exempt. For a typo, broken link or internal maintainer task, explain the exception and ask a maintainer to add `issue-exempt` to the PR before reopening it.

### AI-assisted contributions

AI tools are welcome. You are responsible for every line you submit. Read the entire change, reproduce reported bugs yourself and explain how you verified the result. Keep speculative safeguards, unrelated refactors and unnecessary abstractions out of the PR.

## Make a change

1. Fork the relevant repository and create a branch.
2. Read the relevant documentation and existing implementation. Keep the change focused and preserve unrelated work.
3. Add or update tests when they help verify a behavior change. Keep English and Chinese documentation consistent when changing shared content.
4. Run the checks appropriate to the change and open a pull request. Describe the problem, the change, how it was verified, and any checks you could not run.

Agents should follow the same workflow, inspect repository instructions where present, and report what they actually verified. Do not include credentials, private data, model weights, or generated outputs in a contribution.

## Local checks

The project requires Python 3.10 or newer. For code changes, set up an appropriate environment and install the project and test dependencies:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The installation includes PyTorch and other substantial dependencies. Model, GPU, or optional-dependency tests may require additional setup; see [scripts/README.md](scripts/README.md) and the relevant evaluation or serving documentation. For a focused change, run the relevant tests first. Documentation-only changes can be checked with `git diff --check` and a review of links and examples; they do not require downloading models.

The backend protocol CI runs cross-repository adapter checks; see [.github/workflows/backend-contract.yml](.github/workflows/backend-contract.yml). If a check needs an environment you do not have, say so in the pull request.

## Releasing

Minor versions mark model releases; patch versions mark code or documentation changes without new weights. To cut a release:

1. In [CHANGELOG.md](CHANGELOG.md), move the `Unreleased` entries under a new version heading with today's date and update the compare links at the bottom.
2. Set the same version in `pyproject.toml` and add an entry to the News section in both READMEs.
3. Commit, then create an annotated tag and push it with the branch: `git tag -a vX.Y.Z -m "<summary>"` and `git push origin main vX.Y.Z`.
4. Create the GitHub Release from the tag, using that version's CHANGELOG section as the notes.

Never move or reuse an existing tag; a correction gets a new patch version.

Contributions are subject to the repository's [Apache 2.0 license](LICENSE); third-party models and datasets have their own licenses.
