# Valen-Decision contributor cards

The [workflow](../../.github/workflows/contributors.yml) runs on pushes to `main`.
It writes the four bilingual light and dark cards, avatar cache and [profile directory](https://github.com/Valen-Team/Valen/tree/contributor-cards) to `contributor-cards` only when they change. Daily and manual runs refresh cached avatars.

Add a GitHub login to [people.json](people.json) to credit work outside a PR. The list preserves the original README credits. Authors of PRs merged into `main` follow in first-merge order, once per login regardless of case. Bots and deleted PR authors are skipped.

With Node 24 and an authenticated GitHub CLI, run from the repository root.

```sh
node scripts/contributors/generate.mjs
node --test scripts/contributors/contributors.test.mjs
```

Preview the cards in `out/contributor-cards/`. Pass `--refresh` to reload avatars or `--sync` to update the inline profile links in both READMEs for a docs PR. A failed download keeps the cached avatar. If no copy exists, publication stops and the last published cards stay live.

Adapted from [Open Skydive’s contributor cards](https://github.com/Valen-Team/open-skydive/tree/636c844ada3c89c6bc8a7d5bc61a6ef0a65cf0fa/tools/contributors).
