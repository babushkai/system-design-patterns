// A single uninterrupted path can be typeset like a numbered strip in a
// field guide. Keep the routed graph for any branches, edge text or groups.
export function drawChain(root, element) {
  const nodes = [...root.querySelectorAll('.node[data-id]')]
  const edges = [...root.querySelectorAll('.flowchart-link')]
  if (nodes.length < 4 || edges.length !== nodes.length - 1 ||
      root.querySelector('.cluster, .edgeLabel[transform], .edge-pattern-dotted, .edge-pattern-dashed')) return

  const byId = new Map(nodes.map(node => [node.dataset.id, node]))
  const next = new Map()
  const targets = new Set()
  for (const edge of edges) {
    if (edge.hasAttribute('marker-start') || !edge.getAttribute('marker-end')?.includes('pointEnd') ||
        !edge.classList.contains('edge-pattern-solid')) return
    const source = [...edge.classList].find(name => name.startsWith('LS-'))?.slice(3)
    const target = [...edge.classList].find(name => name.startsWith('LE-'))?.slice(3)
    if (!byId.has(source) || !byId.has(target) || next.has(source) || targets.has(target)) return
    next.set(source, target)
    targets.add(target)
  }
  const order = []
  let current = nodes.find(node => !targets.has(node.dataset.id))
  while (current && order.length < nodes.length) {
    order.push(current)
    current = byId.get(next.get(current.dataset.id))
  }
  if (order.length !== nodes.length || current) return
  const widths = nodes.map(node => +node.dataset.captionWidth)
  if (widths.some(width => !width)) return
  const width = Math.max(430, ...widths.map(width => width + 210))
  const strip = element('g', {class:'strip'})
  let y = 0
  for (const [index, node] of order.entries()) {
    const height = Math.max(108, +node.dataset.captionHeight + 20)
    const top = y + height / 2
    const illustration = node.querySelector('[data-drawing]')
    const caption = node.querySelector('.label')
    const n = element('text', {x: 4, y: top + 5, class: 'step'})
    n.textContent = String(index + 1).padStart(2, '0')
    strip.append(n)
    illustration.setAttribute('transform', `translate(46 ${top - 44})`)
    caption.setAttribute('transform', `translate(177 ${top - node.dataset.captionHeight / 2})`)
    for (const t of caption.querySelectorAll('text,tspan')) t.setAttribute('text-anchor','start')
    strip.append(illustration, caption)
    y += height
    if (index < order.length - 1) {
      strip.append(element('path', {
        d:`M2 ${y}H72M128 ${y}H${width}`, stroke:'var(--rule)', 'stroke-width':0.7,
      }))
      strip.append(element('path', {
        d:`M100 ${y-12}v23m-6-7l6 7 6-7`, stroke:'var(--stream)', 'stroke-width':1.7, fill:'none',
      }))
    }
  }
  root.querySelector('g.root').replaceWith(strip)
  root.setAttribute('viewBox', `0 0 ${width} ${y}`)
}
