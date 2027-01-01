# Reviewing contributions to Valen

Apply the [issue-first policy](CONTRIBUTING.md#issue-first) and its exceptions to new PRs. PRs already open when the policy takes effect follow the previous process. Direct security or privacy reports to the [private reporting channel](SECURITY.md).

## Triage an issue

1. Start at `needs triage`. Summarize the user's goal and obstacle. Ask only for missing details. Use `needs reproduction` when you need an example.
2. Mark verified bugs `bug` and `confirmed`. Link duplicates and explain `wontfix` decisions.
3. Write down the scope, starting point and acceptance criteria. On approval, replace triage labels with `ready for PR` to list the issue under [available tasks](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22). Assign it when claimed. After two days without a PR or update, unassign it. Remove `ready for PR` if deferred. Close completed or superseded tasks with a link.

**分流时**先标 `needs triage`，概括目标和困难，只追问缺失的信息。需要示例时标 `needs reproduction`。已复现的故障标 `bug` 和 `confirmed`，重复问题链接原帖，`wontfix` 说明原因。

**[可认领任务](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22)** 写清范围、入手位置和验收方式。获批后将分流标签换成 `ready for PR`，有人认领再分配。两天未提 PR 也未更新进展就解除分配。暂缓时移除 `ready for PR`，已完成或被替代的任务附链接关闭。

## Review a PR

- Check that the linked issue has `ready for PR`, the work is assigned to the author and the change fits the agreed scope. A `confirmed` bug still needs agreement on the fix.
- If the author has two other PRs awaiting review, ask them to finish one first unless a maintainer agreed to more.
- Check the reproduction or use case and the author's verification, including any generated code. Compare the reported checks with the [local checks](CONTRIBUTING.md#local-checks) relevant to the change.

### Automatic closures

The workflow explains missing or ineligible issues before closing the PR. Check the proposed scope and the two-PR limit manually. For a typo, a broken link or internal maintainer housekeeping, add `issue-exempt` to the PR and reopen it. A claim in the PR description cannot grant an exemption.
