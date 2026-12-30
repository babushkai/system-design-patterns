import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'

const read = file => readFileSync(new URL('../.vitepress/' + file, import.meta.url), 'utf8')
export const modules = new Map(['artwork', 'chains', 'subjects', 'plate', 'quadrants', 'layouts'].map(name =>
  [name + '.mjs', readFileSync(new URL('./engraving/' + name + '.mjs', import.meta.url), 'utf8')]))
const version = createHash('sha256').update([...modules.values()].join('\n')).digest('hex')
export const styles = read('diagram.css')
export const theme = JSON.parse(read('mermaid-theme.json'))
theme.themeVariables.fontFamily = "Charter, Georgia, 'Noto Serif JP', serif"
theme.themeVariables.fontSize = '18px'
// Measure group headings at the weight used by the final SVG.
theme.themeCSS = '.cluster-label tspan { font-weight: bold; }'
theme.quadrantChart = { width: 720, height: 680, pointTextPadding: 8 }
theme.flowchart = { htmlLabels: false, curve: 'linear', nodeSpacing: 38, rankSpacing: 54 }
theme.sequence = {
  actorFontFamily: theme.themeVariables.fontFamily,
  messageFontFamily: theme.themeVariables.fontFamily,
  noteFontFamily: theme.themeVariables.fontFamily,
  actorFontSize: 18,
  messageFontSize: 18,
  noteFontSize: 18,
}

// An illustrated plate can replace the web rendering while preserving the book source.
export function illustration(source) {
  const name = source.trim().match(/^%% illustration: ([a-z0-9-]+)$/m)?.[1]
  return name && read('illustrations/' + name + '.svg')
}

export function diagramId(source) {
  const svg = illustration(source)
  const hash = createHash('sha256')
  if (svg) hash.update(svg)
  else hash.update(version).update(JSON.stringify(theme)).update(styles).update(source.trim())
  return hash.digest('hex').slice(0, 20)
}

// Look up the checked-in SVG by source, independent of the technical
// renderer's theme and version. Identical diagrams share one drawing.
const plates = JSON.parse(read('illustrations/index.json'))
function plateName(source) {
  const key = createHash('sha256').update(source.trim()).digest('hex').slice(0, 20)
  return plates[key]
}

export function plateFor(source) {
  const name = plateName(source)
  if (!name) return
  const svg = read('illustrations/' + name + '.svg')
  const id = createHash('sha256').update(svg).digest('hex').slice(0, 20)
  const title = svg.match(/<title[^>]*>([^<]+)<\/title>/)?.[1]
  // Hand-drawn figures can use the worked example instead of the default graph layout.
  const customLayout = /<svg\b[^>]*\bdata-layout="custom"/.test(svg)
  return { id, name, title, customLayout }
}
