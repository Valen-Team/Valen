# Reviewing contributions to Valen

Apply the [issue-first policy](CONTRIBUTING.md#issue-first) and its exceptions to new PRs. PRs already open when the policy takes effect follow the previous process. Direct security or privacy reports to the [private reporting channel](SECURITY.md).

## Triage an issue

1. Start reports and proposals at `needs triage`. If a report lacks evidence, ask for a minimal reproduction and use `needs reproduction`.
2. Once you verify a bug, mark it `bug` and `confirmed`. For proposals, agree on the use case and how to verify the result. Link the original issue for a `duplicate` or explain a `wontfix` decision.
3. Record the accepted scope before adding `ready for PR`. Remove outdated status labels as the issue progresses. Assign the work to the contributor who claims it. After two days without a PR or an update, make it available again.

## Review a PR

- Check that the linked issue has `ready for PR`, the work is assigned to the author and the change fits the agreed scope. A `confirmed` bug still needs agreement on the fix.
- If the author has two other PRs awaiting review, ask them to finish one first unless a maintainer agreed to more.
- Check the reproduction or use case and the author's verification, including any generated code. Compare the reported checks with the [local checks](CONTRIBUTING.md#local-checks) relevant to the change.

### Automatic closures

The workflow explains missing or ineligible issues before closing the PR. Check the proposed scope and the two-PR limit manually. For a typo, a broken link or internal maintainer housekeeping, add `issue-exempt` to the PR and reopen it. A claim in the PR description cannot grant an exemption.
