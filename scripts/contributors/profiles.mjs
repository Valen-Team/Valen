import { setTimeout as delay } from 'node:timers/promises'

export function contributors(credits, pulls) {
  const names = new Map()
  function add(login) {
    if (typeof login !== 'string' || !/^[a-z0-9-]{1,39}$/i.test(login)) {
      throw new Error('Invalid GitHub login')
    }
    const key = login.toLowerCase()
    if (!names.has(key)) names.set(key, login)
  }

  for (const login of credits) add(login)
  if (!names.size || names.size !== credits.length) {
    throw new Error('Check people.json for an empty list or duplicate names')
  }
  for (const { author } of pulls.sort((a, b) => a.mergedAt.localeCompare(b.mergedAt))) {
    if (author?.__typename === 'User' && author.login !== 'ghost') add(author.login)
  }
  return [...names.values()]
}

async function portrait(login) {
  const response = await fetch(`https://github.com/${login}.png?size=128`, {
    signal: AbortSignal.timeout(15000),
  })
  const type = response.headers.get('content-type')?.split(';')[0]
  if (!response.ok || !['image/png', 'image/jpeg', 'image/webp'].includes(type)) {
    throw new Error(`Unexpected avatar response for ${login} (${response.status})`)
  }
  const bytes = Buffer.from(await response.arrayBuffer())
  if (bytes.length < 64 || bytes.length > 512000) throw new Error(`Invalid avatar size for ${login}`)
  return `data:${type};base64,${bytes.toString('base64')}`
}

export async function avatarsFor(people, cache, refresh) {
  const queue = [...people]
  const images = new Map()
  async function worker() {
    while (queue.length) {
      const login = queue.shift()
      const saved = cache[login]
      if (typeof saved === 'string' && /^data:image\/(png|jpeg|webp);base64,[a-zA-Z0-9+/]+=*$/.test(saved)) {
        images.set(login, saved)
        if (!refresh) continue
      }
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          images.set(login, await portrait(login))
          break
        } catch (error) {
          if (attempt < 3) await delay(800 * attempt)
          else if (!images.has(login)) throw error
          else console.warn(`Keeping the previous avatar for ${login}`)
        }
      }
    }
  }
  await Promise.all(Array.from({ length: 6 }, worker))
  return Object.fromEntries(people.map(login => [login, images.get(login)]))
}
