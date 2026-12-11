// npm run docs:dev and docs:build generate missing SVGs using installed Chrome.
// Set CHROME_PATH for another Chromium binary. Restart the dev server after editing
// Mermaid sources or the embedded theme so new asset URLs are generated.
import { existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { diagramId, styles, theme } from './diagram-id.mjs'

const output = 'public/diagrams'
mkdirSync(output, { recursive: true })
const jobs = new Map()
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
      stale.delete(id + '.svg')
      if (!existsSync(path)) jobs.set(id, { file, source, path })
    }
  }
  console.log(prefix || 'en/', count, 'diagrams')
}

// Only remove obsolete, generated filenames in the ignored diagram cache.
for (const name of stale) unlinkSync(output + '/' + name)
if (!jobs.size) process.exit(0)
const browser = await chromium.launch(process.env.CHROME_PATH
  ? { executablePath: process.env.CHROME_PATH }
  : { channel: 'chrome' })
const pending = jobs.entries()
const errors = []
async function render() {
  const page = await browser.newPage()
  await page.route('**/*', route => route.abort())
  await page.addScriptTag({ path: 'node_modules/mermaid/dist/mermaid.min.js' })
  await page.evaluate(theme => {
    window.mermaid.initialize({ ...theme, startOnLoad: false, htmlLabels: false,
      deterministicIds: true })
  }, theme)
  for (const [id, { file, source, path }] of pending) {
    try {
      const svg = await page.evaluate(async ({ id, source, styles }) => {
        const { svg } = await window.mermaid.render('diagram-' + id, source)
        const doc = new DOMParser().parseFromString(svg, 'image/svg+xml')
        const root = doc.documentElement
        const box = root.viewBox?.baseVal
        if (!box?.width || !box.height || root.querySelector('script,foreignObject')) {
          throw Error('Invalid SVG: ' + root.textContent.slice(0, 120))
        }
        // Keep author-specified color distinctions in the book's muted palette.
        for (const shape of root.querySelectorAll('.node > [style]')) {
          const rgb = shape.style.fill.match(/\d+/g)?.map(Number)
          if (!rgb || rgb.length < 3) continue
          const [r, g, b] = rgb
          const tint = b > r && b > g ? 'blue' : g > r ? 'sage' : g > b + 12 ? 'gold' : 'rose'
          shape.style.setProperty('--tint', 'var(--' + tint + ')')
        }
        // A short marginal rule marks each process and each sequence participant.
        for (const box of root.querySelectorAll('rect.actor, .node > rect.basic')) {
          const rule = doc.createElementNS(root.namespaceURI, 'path')
          const x = Number(box.getAttribute('x'))
          const y = Number(box.getAttribute('y'))
          const w = Number(box.getAttribute('width'))
          const h = Number(box.getAttribute('height'))
          rule.setAttribute('class', 'folio-rule')
          rule.setAttribute('d', box.classList.contains('actor')
            ? `M${x} ${y}h${w}`
            : `M${x} ${y + 4}v${h - 8}`)
          box.after(rule)
        }
        // Keep the middle axis clear for points falling on the quadrant boundary.
        for (const label of root.querySelectorAll('.quadrant:nth-child(n+3) text')) {
          const height = Number(label.previousElementSibling.getAttribute('height'))
          label.setAttribute('y', height - 27)
        }
        const style = doc.createElementNS(root.namespaceURI, 'style')
        style.textContent = styles
        root.append(style)
        root.removeAttribute('style')
        root.setAttribute('width', Math.ceil(box.width))
        root.setAttribute('height', Math.ceil(box.height))
        return new XMLSerializer().serializeToString(root)
      }, { id, source, styles })
      writeFileSync(path, svg)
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
console.log('Rendered', jobs.size, 'unique SVGs')
