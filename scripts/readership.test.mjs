import assert from 'node:assert/strict'
import test from 'node:test'
import { SITE_URL, canonicalPath } from '../.vitepress/site.mjs'
import { beforeSend, countPage, privacyState, setAnalytics } from '../.vitepress/theme/readership.mjs'

function browser(overrides = {}) {
  const stored = new Map()
  return {
    location: { origin: SITE_URL },
    document: { referrer: '' },
    navigator: {},
    localStorage: {
      getItem: key => stored.get(key),
      setItem: (key, value) => stored.set(key, value),
      removeItem: key => stored.delete(key),
    },
    ...overrides,
  }
}

test('both editions report the same paths as their canonical links', () => {
  assert.equal(canonicalPath('index.md'), '/')
  assert.equal(canonicalPath('ja/index.md'), '/ja/')
  assert.equal(canonicalPath('ja/08-case-studies/14-openai-skydive.md'), '/ja/08-case-studies/14-openai-skydive')
  assert.equal(canonicalPath('part/02-index.md'), '/part/02-index')
})

test('previews, privacy signals and unreadable preferences prevent loading analytics', () => {
  for (const settings of [
    { location: { origin: 'http://localhost:5173' } },
    { location: { origin: SITE_URL + '.example.org' } },
    { navigator: { doNotTrack: '1' } },
    { navigator: { globalPrivacyControl: true } },
    { localStorage: { getItem() { throw new Error('denied') } } },
  ]) {
    assert.equal(privacyState(browser(settings)), 'blocked')
  }
})

test('external referrers may supply an origin but no private path, query or fragment', () => {
  const state = referrer => privacyState(browser({ document: { referrer } }))
  assert.equal(state('https://example.org/'), 'on')
  assert.equal(state(SITE_URL + '/ja/'), 'on')
  assert.equal(state('https://example.org/private'), 'blocked')
  assert.equal(state('https://example.org/?token=secret'), 'blocked')
  assert.equal(state('https://example.org/#private'), 'blocked')
})

test('only page views are sent, with the preference checked again when the SDK drains its queue', t => {
  const win = browser()
  const scripts = []
  globalThis.window = win
  globalThis.localStorage = win.localStorage
  globalThis.document = {
    createElement: () => ({ dataset: {} }),
    head: { querySelector: () => null, appendChild: script => scripts.push(script) },
  }
  t.after(() => {
    delete globalThis.document
    delete globalThis.localStorage
    delete globalThis.window
  })

  const page = { relativePath: 'ja/index.md' }
  countPage({ relativePath: '404.md' })
  countPage({ ...page, isNotFound: true })
  assert.equal(setAnalytics(false), 'off')
  countPage(page)
  assert.equal(scripts.length, 0)
  assert.equal(setAnalytics(true), 'on')
  countPage(page)
  countPage({ relativePath: 'index.md' })
  assert.equal(scripts.length, 1)
  assert.equal(scripts[0].dataset.disableAutoTrack, '1')
  assert.deepEqual(win.vaq.filter(([type]) => type === 'pageview').map(([, data]) => data.path), ['/ja/', '/'])
  const view = { type: 'pageview', url: SITE_URL + '/ja/?highlight=secret#heading' }
  assert.deepEqual(beforeSend(view), { type: 'pageview', url: SITE_URL + '/ja/' })
  assert.equal(beforeSend({ ...view, type: 'event' }), null)
  setAnalytics(false)
  assert.equal(beforeSend(view), null)
  setAnalytics(true)
  win.localStorage.setItem = () => { throw new Error('full') }
  assert.equal(setAnalytics(false), 'blocked')
  assert.equal(beforeSend(view), null)
})
