// Run after npm run diagrams. Compare computed text colors to the diagram
// paper, including any class-specific colors injected by the graph renderer.
import { readFileSync, readdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const folder = new URL('../public/diagrams/', import.meta.url)
const files = readdirSync(folder).filter(file => /^[a-f0-9]{20}\.svg$/.test(file))
if (!files.length) throw Error('Run npm run diagrams before checking readability')

async function inspect({ name, source }) {
  // Isolate each embedded stylesheet and disable script execution in the SVG.
  const frame = document.createElement('iframe')
  frame.setAttribute('sandbox', 'allow-same-origin')
  const ready = new Promise(resolve => { frame.onload = resolve })
  frame.srcdoc = source
  document.body.append(frame)
  await ready
  try {
    const doc = frame.contentDocument
    const svg = doc.querySelector('svg')
    const bounds = svg.getBoundingClientRect()
    const issues = []
    // In srcdoc, :root targets the HTML wrapper. Check both surfaces, then
    // use the page's paper color as the backdrop for the contrast calculation.
    for (const surface of [doc.documentElement, svg]) {
      if (getComputedStyle(surface).backgroundColor !== 'rgba(0, 0, 0, 0)') {
        issues.push(`${name} has an opaque background`)
      }
    }
    doc.body.style.backgroundColor = 'var(--paper)'
    const paper = getComputedStyle(doc.body).backgroundColor
    let count = 0

    function luminance(color) {
      const match = color.match(/^rgb\((\d+), (\d+), (\d+)\)$/)
      if (!match) throw Error(name + ' unexpected paint ' + color)
      const [r, g, b] = match.slice(1).map(channel => {
        const value = Number(channel) / 255
        return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
      })
      return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    const background = luminance(paper)
    for (const label of doc.querySelectorAll('tspan, text:not(:has(tspan))')) {
      const text = label.textContent.trim()
      if (!text) continue
      count++
      const foreground = luminance(getComputedStyle(label).fill)
      const ratio = (Math.max(background, foreground) + 0.05) /
        (Math.min(background, foreground) + 0.05)
      if (ratio < 4.5) issues.push(`${name} low contrast (${ratio.toFixed(2)}) on ${text}`)
      const box = label.getBoundingClientRect()
      if (box.left < bounds.left - 1 || box.right > bounds.right + 1 ||
          box.top < bounds.top - 1 || box.bottom > bounds.bottom + 1) {
        issues.push(`${name} clipped label ${text}`)
      }
    }
    return { count, issues }
  } finally {
    frame.remove()
  }
}

const browser = await chromium.launch(process.env.CHROME_PATH
  ? { executablePath: process.env.CHROME_PATH }
  : { channel: 'chrome' })
try {
  for (const colorScheme of ['light', 'dark']) {
    const page = await browser.newPage({ colorScheme })
    await page.route('**/*', route => route.abort())
    let count = 0
    for (let i = 0; i < files.length; i += 12) {
      const results = await Promise.all(files.slice(i, i + 12).map(name =>
        page.evaluate(inspect, { name, source: readFileSync(new URL(name, folder), 'utf8') })))
      for (const result of results) {
        count += result.count
        if (result.issues.length) {
          console.error(result.issues.join('\n'))
          process.exitCode = 1
        }
      }
    }
    console.log(`Checked ${count} labels on ${files.length} ${colorScheme} diagrams`)
    await page.close()
  }
} finally {
  await browser.close()
}
