// Regular builds publish the checked-in SVG files. Use --refresh to redraw the
// source-based figures with Chrome after changing the technical layout.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { diagramId, illustration, plateFor, modules, styles, theme } from './diagram-id.mjs'

const output = 'public/diagrams'
mkdirSync(output, { recursive: true })
const jobs = new Map()
const refresh = process.argv.includes('--refresh')
const customLayouts = new Set([
  'cache-tiers',
  '02-distributed-databases-03-leaderless-replication-1',
  '06-scaling-01-load-balancing-1',
])
// Preserve shared cache hierarchy URLs when the artwork changes.
const cacheLinks = ['cache-tiers.svg', 'eb64ae72f2224699b50c.svg']
let cacheDiagram
const stale = new Set(readdirSync(output).filter(name => /^[a-f0-9]{20}\.svg$/.test(name)))
const { parts } = JSON.parse(readFileSync('book.manifest.json'))
for (const prefix of ['', 'ja/']) {
  let count = 0
  for (const { route } of parts.flatMap(part => part.chapters)) {
    const file = prefix + route + '.md'
    const text = readFileSync(file, 'utf8').replaceAll('\r\n', '\n')
    for (const match of text.matchAll(/^(`{3}|~~~)mermaid[^\n]*\n([^]*?)\n\1[ \t]*$/gm)) {
      count++
      const source = match[2].trim()
      const id = diagramId(source)
      const path = `${output}/${id}.svg`
      const plate = plateFor(source)
      if (plate && refresh && !plate.customLayout && !customLayouts.has(plate.name)) {
        jobs.set(id, { file, source, path: '.vitepress/illustrations/' + plate.name + '.svg' })
        continue
      }
      if (plate) {
        const { name, id } = plate
        const asset = id + '.svg'
        const target = output + '/' + asset
        stale.delete(asset)
        if (!existsSync(target)) copyFileSync('.vitepress/illustrations/' + name + '.svg', target)
        if (name === 'cache-tiers') cacheDiagram = target
        continue
      }
      stale.delete(id + '.svg')
      if (existsSync(path)) continue
      const svg = illustration(source)
      if (svg) writeFileSync(path, svg)
      else jobs.set(id, { file, source, path })
    }
  }
  console.log(prefix || 'en/', count, 'diagrams')
}

// Only remove obsolete, generated filenames in the ignored diagram cache.
const finish = () => {
  if (cacheDiagram) {
    for (const name of cacheLinks) {
      const target = output + '/' + name
      if (target !== cacheDiagram) copyFileSync(cacheDiagram, target)
      stale.delete(name)
    }
  }
  for (const name of stale) unlinkSync(output + '/' + name)
}
if (!jobs.size) {
  finish()
  process.exit(0)
}
const browser = await chromium.launch(process.env.CHROME_PATH
  ? { executablePath: process.env.CHROME_PATH }
  : { channel: 'chrome' })
const pending = jobs.entries()
const errors = []
async function render() {
  const page = await browser.newPage()
  // Provide browser modules from the checkout without starting a server.
  const origin = 'https://plates.invalid/'
  await page.route('**/*', route => {
    const url = route.request().url()
    if (url === origin) return route.fulfill({ contentType: 'text/html', body: '<!doctype html>' })
    const body = url.startsWith(origin) && modules.get(url.slice(origin.length))
    return body ? route.fulfill({ contentType: 'text/javascript', body }) : route.abort()
  })
  await page.goto(origin)
  await page.addScriptTag({ path: 'node_modules/mermaid/dist/mermaid.min.js' })
  await page.evaluate(theme => {
    window.mermaid.initialize({ ...theme, startOnLoad: false, htmlLabels: false,
      deterministicIds: true })
  }, theme)
  for (const [id, { file, source, path }] of pending) {
    try {
      const svg = await page.evaluate(async input => {
        const { renderPlate } = await import('/plate.mjs')
        return renderPlate(input)
      }, { id, source, styles })
      writeFileSync(path, svg.replaceAll('><', '>\n<').replace(/[ \t]+$/gm, '') + '\n')
    } catch (error) {
      errors.push(file)
      console.error(file, error.message.slice(0, 300))
    }
  }
}
try {
  await Promise.all([render(), render()])
} finally {
  await browser.close()
}
if (errors.length) throw Error(`${errors.length} diagrams failed`)
if (!refresh) finish()
console.log('Rendered', jobs.size, 'unique SVGs')
