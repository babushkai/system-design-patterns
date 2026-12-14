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
  // Measure the final caption style. A bold serif title can be considerably
  // wider than the regular face used for routing the original graph.
  const ruler = element('svg', {width: 0, height: 0})
  document.body.append(ruler)
  const metrics = order.map(node => {
    const caption = node.querySelector('.label')
    const lines = [...caption.querySelectorAll('tspan')]
    lines.forEach((line, i) => {
      line.style.font = (i ? '18px' : 'bold 21px') + " Charter, Georgia, 'Noto Serif JP', serif"
      line.setAttribute('dy', i ? '1.35em' : '1em')
    })
    const probe = caption.cloneNode(true)
    ruler.append(probe)
    const {width, height} = probe.getBBox()
    return {width: Math.ceil(width), height: Math.ceil(height)}
  })
  ruler.remove()
  const width = Math.max(340, ...metrics.map(m => m.width + 124))
  const strip = element('g', {class:'strip'})
  let y = 0
  for (const [index, node] of order.entries()) {
    const height = Math.max(68, metrics[index].height + 24)
    const top = y + height / 2
    const illustration = node.querySelector('[data-drawing]')
    const caption = node.querySelector('.label')
    const n = element('text', {x: 9, y: top + 6, class: 'step'})
    n.textContent = String(index + 1).padStart(2, '0')
    strip.append(n)
    illustration.setAttribute('transform', `translate(40 ${top - 22}) scale(.5)`)
    caption.setAttribute('transform', `translate(102 ${top - metrics[index].height / 2})`)
    for (const t of caption.querySelectorAll('text,tspan')) t.setAttribute('text-anchor','start')
    strip.append(illustration, caption)
    y += height
    if (index < order.length - 1) {
      strip.append(element('path', {
        d:`M2 ${y}H48M86 ${y}H${width}`, stroke:'var(--rule)', 'stroke-width':1.2,
      }))
      strip.append(element('path', {
        d:`M67 ${y-12}v23m-6-7l6 7 6-7`, stroke:'var(--stream)', 'stroke-width':2.3, fill:'none',
      }))
    }
  }
  root.querySelector('g.root').replaceWith(strip)
  root.setAttribute('viewBox', `0 0 ${width} ${y}`)
}
