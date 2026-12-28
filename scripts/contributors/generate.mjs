// Adapted from Valen-Team/open-skydive for Valen-Decision.
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { avatarsFor, contributors } from './profiles.mjs'
import { renderCards } from './render.mjs'

const root = new URL('../../', import.meta.url)
const credits = new URL('./people.json', import.meta.url)
const output = new URL('out/contributor-cards/', root)
const cacheFile = new URL('avatars.json', output)
const query = `query($endCursor: String) {
  repository(owner: "Valen-Team", name: "Valen") {
    pullRequests(first: 100, states: MERGED, baseRefName: "main", after: $endCursor) {
      nodes { mergedAt author { __typename login } }
      pageInfo { hasNextPage endCursor }
    }
  }
}`
const pages = JSON.parse(execFileSync('gh', [
  'api', 'graphql', '--paginate', '--slurp', '-f', 'query=' + query,
], { encoding: 'utf8' }))
const pulls = pages.flatMap(page => page.data.repository.pullRequests.nodes)
if (!pulls.length) throw new Error('Expected merged pull requests')
const people = contributors(JSON.parse(await readFile(credits, 'utf8')), pulls)
const links = people.map(login => `[@${login}](https://github.com/${login})`).join(' · ')

await mkdir(output, { recursive: true })
let cache = {}
try {
  cache = JSON.parse(await readFile(cacheFile, 'utf8'))
} catch (error) {
  if (error.code !== 'ENOENT') throw error
}
const avatars = await avatarsFor(people, cache, process.argv.includes('--refresh'))
await renderCards(people, avatars, output)
await writeFile(cacheFile, JSON.stringify(avatars, null, 2) + '\n')
await writeFile(new URL('README.md', output),
  `# [Valen-Decision](https://github.com/Valen-Team/Valen) · Contributors / 贡献者 (${people.length})\n\n${links}\n`)

// Refresh the checked-in shortcuts only when preparing a documentation PR.
if (process.argv.includes('--sync')) {
  for (const file of ['README.md', 'README_zh.md']) {
    const path = new URL(file, root)
    const text = await readFile(path, 'utf8')
    const block = /<!-- profiles:start -->[\s\S]*?<!-- profiles:end -->/
    if (!block.test(text)) throw new Error(`Missing profile markers in ${file}`)
    await writeFile(path, text.replace(block, `<!-- profiles:start -->\n\n${links}\n\n<!-- profiles:end -->`))
  }
}

console.log(`Generated four cards and ${people.length} profiles from ${pulls.length} merged PRs and people.json`)
