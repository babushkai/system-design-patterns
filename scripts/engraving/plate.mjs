import { drawLayout } from './layouts.mjs'
import { drawChain } from './chains.mjs'
import { cuts, textures } from './artwork.mjs'
import { subject } from './subjects.mjs'
import { drawMatrix } from './quadrants.mjs'

const ns = 'http://www.w3.org/2000/svg'
function element(tag, attributes = {}) {
  const shape = document.createElementNS(ns, tag)
  for (const [k,v] of Object.entries(attributes)) shape.setAttribute(k, v)
  return shape
}

// Reserve space before Mermaid routes the edges. Only measure node captions,
// never edge labels, group titles, annotations or start/end markers. Restore
// the browser API even when a chapter contains a parse error.
async function layout(id, source, dense = false) {
  const proto = SVGTextElement.prototype
  const measure = proto.getBBox
  const compact = /^(flowchart|graph)\s+(TD|TB)/m.test(source) &&
    !/\bsubgraph\b/.test(source) && source.split('-->').length > 5
  proto.getBBox = function (...args) {
    const bounds = measure.apply(this, args)
    if (!this.matches('.node:not(.statediagram-note) > .label > text') ||
        !this.textContent.trim()) return bounds

    const state = this.closest('.statediagram-state')
    const width = Math.ceil(bounds.width)
    const height = Math.ceil(bounds.height)
    const side = dense || (compact && width > 128)
    const scale = state ? 0.68 : dense ? 0.66 : side ? 0.82 : 1
    this.dataset.layout = JSON.stringify({ width, height, side, scale })
    return new DOMRect(0, 0,
      side ? width + 100 : Math.max(width, 108 * scale),
      side ? Math.max(height, 90 * scale) : height + 91 * scale)
  }
  try {
    return (await window.mermaid.render('diagram-' + id, source)).svg
  } finally {
    delete proto.getBBox
  }
}

// Ship only the woodcuts used on this page, including any nested components.
function engraver(root) {
  const defs = element('defs')
  defs.innerHTML = textures
  root.prepend(defs)
  const used = new Set()
  function include(name) {
    if (used.has(name)) return
    if (!cuts[name]) throw Error('Missing drawing: ' + name)
    used.add(name)
    const group = element('g', {id: 'cut-' + name, class: 'engraving'})
    group.innerHTML = cuts[name]
    for (const ref of group.querySelectorAll('use')) include(ref.getAttribute('href').slice(5))
    defs.append(group)
  }
  return (name, x, y, scale = 1) => {
    include(name)
    return element('use', {
      href: '#cut-' + name, 'data-drawing': name,
      transform: `translate(${x} ${y}) scale(${scale})`,
    })
  }
}

function drawNodes(root, cut) {
  const state = root.getAttribute('aria-roledescription') === 'stateDiagram'
  for (const text of root.querySelectorAll('.node > .label > text[data-layout]')) {
    const label = text.parentElement
    const node = label.parentElement
    const shape = node.querySelector(':scope > :is(rect,path,circle,polygon,ellipse)')
    const { width, height: firstHeight, side, scale } = JSON.parse(text.dataset.layout)
    const details = [...label.querySelectorAll('text')].slice(1)
    const height = firstHeight + 20 * details.length
    if (details.length) {
      node.querySelector('.divider')?.remove()
      details.forEach((detail, i) => detail.setAttribute('transform', 'translate(0 ' + (firstHeight + i * 20) + ')'))
    }
    node.dataset.captionWidth = width
    node.dataset.captionHeight = height
    delete text.dataset.layout
    const type = state ? 'state' : shape?.matches('polygon') ? 'decision'
      : shape?.matches('path') ? 'cylinder' : 'component'
    const lines = [...label.querySelectorAll('tspan')]
    for (const line of lines) {
      // Mermaid's non-HTML output escapes inline emphasis as literal tags.
      line.textContent = line.textContent.replace(/<\/?(?:b|i|em|strong)>/gi, '')
        .replaceAll('&lt;', '<').replaceAll('&gt;', '>')
    }
    const name = subject(lines[0]?.textContent || text.textContent, type)
    const x = side ? -(width + 100) / 2 : -54 * scale
    const y = side ? -44 * scale : -(height + 91 * scale) / 2
    const captionX = side ? 50 : 0
    const captionY = side ? -height / 2 : y + 91 * scale
    if (shape) {
      const color = shape.style.fill
      if (color && color !== 'none') {
        const [r,g,b] = color.match(/\d+/g)?.map(Number) || []
        if (r !== undefined) {
          const tint = b > r && b > g ? 'blue' : g > r ? 'sage' : g > b + 12 ? 'gold' : 'rose'
          node.insertBefore(element('rect', {
            x: captionX - width / 2 - 4, y: captionY - 1, width: width + 8,
            height: height + 2, style: 'stroke:none;fill:var(--' + tint + ')',
          }), label)
        }
      }
      shape.remove()
    }
    label.setAttribute('transform', `translate(${captionX} ${captionY})`)
    text.setAttribute('text-anchor', 'middle')
    for (const line of lines) line.setAttribute('text-anchor', 'middle')
    node.insertBefore(cut(name, x, y, scale), label)
  }
}

function drawSequence(root, cut) {
  const bounds = root.viewBox.baseVal
  const extra = 97
  root.setAttribute('viewBox', [bounds.x, bounds.y - extra, bounds.width, bounds.height + extra].join(' '))
  for (const box of root.querySelectorAll('rect.actor')) {
    const text = box.parentElement.querySelector('text.actor')
    const x = Number(box.getAttribute('x'))
    const y = Number(box.getAttribute('y'))
    const w = Number(box.getAttribute('width'))
    const h = Number(box.getAttribute('height'))
    const top = box.classList.contains('actor-top')
    if (top) {
      box.before(cut(subject(text.textContent, 'participant'), x + w / 2 - 54, y - 85))
      const lifeline = box.parentElement.parentElement.querySelector('line[id^="actor"]')
      if (lifeline) lifeline.setAttribute('y1', y + h - 9)
    }
    const ruleY = top ? y + h - 9 : y + 9
    box.before(element('path', {
      d: `M${x + 5} ${ruleY}h${w - 10}`, stroke: 'var(--accent)', 'stroke-width': 1.6,
    }))
    box.remove()
  }
}

export async function renderPlate({ id, source, styles }) {
  const parse = svg => new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement
  let root = parse(await layout(id, source))
  // For a wide graph, compare a downward layout using the same node and edge
  // declarations. Avoid trading an extremely wide drawing for a very tall one.
  const horizontal = /^(flowchart|graph)\s+LR\b/m
  const cost = svg => Math.max(svg.viewBox.baseVal.width, svg.viewBox.baseVal.height * 0.62)
  if (root.viewBox?.baseVal.width > 1050 && horizontal.test(source)) {
    const alternate = parse(await layout(id, source.replace(horizontal, '$1 TB')))
    if (cost(alternate) < cost(root) * .9) root = alternate
  }
  const type = root.getAttribute('aria-roledescription')
  if (type === 'flowchart-v2' && root.viewBox.baseVal.height > 1250) {
    const downward = source.replace(horizontal, '$1 TB')
    const dense = parse(await layout(id, downward, true))
    if (cost(dense) < cost(root) && dense.viewBox.baseVal.height < root.viewBox.baseVal.height) root = dense
  }
  if (!root.viewBox?.baseVal.width || root.querySelector('script,foreignObject')) {
    throw Error('Invalid SVG: ' + root.textContent.slice(0, 120))
  }
  const cut = engraver(root)
  if (type === 'sequence') drawSequence(root, cut)
  else if (type === 'quadrantChart') drawMatrix(root, element)
  else {
    drawNodes(root, cut)
    const layoutName = source.match(/^%% layout: (\w+)$/m)?.[1]
    if (layoutName) drawLayout(root, element, layoutName)
    else if (type === 'flowchart-v2') drawChain(root, element)
    for (const node of root.querySelectorAll('[data-caption-width]')) {
      delete node.dataset.captionHeight
      delete node.dataset.captionWidth
    }
  }
  if (!root.querySelector('[data-drawing]')) throw Error('No illustrations: ' + type)
  const style = element('style')
  style.textContent = styles.replaceAll('#plate', '#' + root.id)
  root.append(style)
  root.removeAttribute('style')
  const { width, height } = root.viewBox.baseVal
  root.setAttribute('width', Math.ceil(width))
  root.setAttribute('height', Math.ceil(height))
  return new XMLSerializer().serializeToString(root)
}
