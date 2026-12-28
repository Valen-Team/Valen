// Adapted from Valen-Team/open-skydive for Valen-Decision.
import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { pathToFileURL } from 'node:url'
import { avatarsFor, contributors } from './profiles.mjs'
import { renderCards } from './render.mjs'

test('keep existing credits and append human authors in first-merge order', () => {
  const pr = (login, mergedAt, type = 'User') => ({ mergedAt, author: { login, __typename: type } })
  const pulls = [
    pr('newer', '2026-02-01'), pr('existing', '2026-02-02'), pr('first', '2026-01-01'),
    pr('First', '2026-03-01'), pr('robot', '2026-01-01', 'Bot'), pr('ghost', '2026-01-01'),
    { mergedAt: '2026-01-01', author: null },
  ]
  assert.deepEqual(contributors(['Existing', 'docs'], pulls), ['Existing', 'docs', 'first', 'newer'])
  assert.throws(() => contributors(['name', 'NAME'], []), /duplicate/)
  assert.throws(() => contributors(['name'], [pr('<invalid>', '2026-01-01')]), /login/)
})

test('render every profile in both themes and languages, centering the last row', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'contributor-cards-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const people = Array.from({ length: 25 }, (_, i) => `person-${i}`)
  const cache = Object.fromEntries(people.map(name => [name, 'data:image/png;base64,AA==']))
  const avatars = await avatarsFor(people, cache, false)
  await renderCards(people, avatars, pathToFileURL(dir + '/'))

  for (const [lang, title] of [['en', 'Contributors'], ['zh', '贡献者']]) {
    for (const theme of ['light', 'dark']) {
      const svg = await readFile(join(dir, `contributors-${lang}-${theme}.svg`), 'utf8')
      assert.ok(svg.includes(`Valen-Decision · ${title} (25)`))
      assert.equal(svg.match(/xlink:href="data:image/g).length, people.length)
      assert.match(svg, /translate\(540 403\)"><title>person-21<\/title>/)
    }
  }
})
