// Fixed routes for dense graphs. Coordinates refer to the centre of each
// engraving. Word counts specify line breaks in the original node labels.
const layouts = {
  capacity: {
    height: 1002,
    nodes: {
      B: [110, 42, 2], L: [523, 42, 1],
      F: [110, 217, 1], Q: [315, 217, 2], U: [523, 217, 1],
      M: [315, 395, 2], P: [315, 580], V: [315, 730, 3],
      S: [315, 897], T: [523, 897, 1],
    },
    paths: {
      'B-F': 'M110 138V172', 'L-U': 'M523 138V172',
      'F-M': 'M110 312V395H256', 'Q-M': 'M315 312V350',
      'U-M': 'M523 312V395H374', 'M-P': 'M315 490V535',
      'P-V': 'M315 651V685', 'V-S': 'M315 826V852',
      'S-T': 'M374 897H464', 'T-U': 'M580 897H612V217H580',
    },
  },
  storage: {
    height: 1055,
    nodes: {
      C: [320, 40], FE: [320, 191, 2, 2], LIFE: [99, 157, 2, 2, 1],
      OBS: [535, 191, 2, 1], META: [137, 396, 2], DATA: [445, 396, 1],
      CAT: [83, 570, 1], EV: [254, 570, 1, 1], PLACE: [445, 570, 1],
      FD1: [111, 766, 1], FD2: [320, 766, 1], FD3: [529, 766, 1],
      SCRUB: [320, 950, 2],
    },
    paths: {
      'C-FE': 'M320 111V146', 'FE-OBS': 'M378 191H477',
      'FE-META': 'M320 310V328H164V351', 'LIFE-META': 'M99 301V351',
      'FE-DATA': 'M320 310V328H445V351', 'DATA-PLACE': 'M445 492V525',
      'META-CAT': 'M137 492V504H83V525', 'META-EV': 'M137 492V504H254V525',
      'PLACE-FD1': 'M445 665V696H111V721', 'PLACE-FD2': 'M445 665V696H320V721',
      'PLACE-FD3': 'M445 665V696H529V721',
      'SCRUB-FD1': 'M320 909V880H111V862', 'SCRUB-FD2': 'M320 909V862',
      'SCRUB-FD3': 'M320 909V880H529V862', 'SCRUB-OBS': 'M379 950H627V327H535V310',
    },
  },
  sidecar: {
    height: 1070,
    headings: { ControlPlane: 126, DataPlane: 390 },
    nodes: {
      INTENT: [126, 91, 2, 2], COMP: [126, 290, 1], DIST: [126, 489, 1],
      STATUS: [126, 688, 2, 2], IN: [390, 91], PEP: [390, 246, 1, 1],
      APP: [390, 450], OUT: [390, 605, 1], DISC: [390, 780, 2, 1],
      REMOTE: [390, 990], ID: [555, 425, 1, 1],
    },
    paths: {
      'INTENT-COMP': 'M126 212V245', 'COMP-DIST': 'M126 386V444',
      'STATUS-COMP': 'M68 688H10V290H68',
      'IN-PEP': 'M390 162V201', 'PEP-APP': 'M390 367V405',
      'APP-OUT': 'M390 521V560', 'OUT-DISC': 'M390 701V735',
      'DISC-REMOTE': 'M390 901V945',
      'DIST-PEP': 'M184 489H267V229H332', 'DIST-OUT': 'M184 489H267V589H332',
      'PEP-STATUS': 'M332 263H233V688H184', 'OUT-STATUS': 'M332 622H233V688H184',
      'ID-PEP': 'M555 382V246H448', 'ID-OUT': 'M555 546V605H448',
    },
  },
}

export function drawLayout(root, element, name) {
  const { height, nodes, paths, headings = {} } = layouts[name]
  // At native size the 20-unit labels match the chapter's 17px body text.
  const scale = 17 / 20
  const group = element('g', {class: 'routed', transform: 'scale(' + scale + ')'})
  const addText = (x, y, value, color = 'var(--ink)') => {
    const label = element('text', {x, y, 'text-anchor': 'middle',
      'font-size': 20, style: 'fill:' + color + ' !important'})
    label.textContent = value
    group.append(label)
    return label
  }
  for (const cluster of root.querySelectorAll('.cluster')) {
    const x = headings[cluster.id]
    if (!x) throw Error('Missing heading ' + cluster.id)
    addText(x, 26, cluster.querySelector('.cluster-label').textContent, 'var(--accent)').setAttribute('font-weight', 'bold')
    group.append(element('path', {d: 'M' + (x-90) + ' 38h180', stroke: 'var(--rule)'}))
  }
  const edges = root.querySelectorAll('.flowchart-link')
  if (edges.length !== Object.keys(paths).length) throw Error('Check routes for ' + name)
  for (const edge of edges) {
    const endpoint = prefix => [...edge.classList].find(c => c.startsWith(prefix)).slice(3)
    const key = endpoint('LS-') + '-' + endpoint('LE-')
    if (!paths[key]) throw Error('Missing route ' + key)
    const feedback = key === 'T-U' || key === 'SCRUB-OBS' || key.endsWith('-STATUS') || key === 'STATUS-COMP'
    const color = feedback ? 'var(--accent)' : 'var(--stream)'
    group.append(element('path', {d: paths[key], stroke: color, fill: 'none',
      'stroke-width': 2.1, 'stroke-linejoin': 'round'}))
    const path = group.lastElementChild
    const end = path.getPointAtLength(path.getTotalLength())
    const prev = path.getPointAtLength(path.getTotalLength() - 1)
    const angle = Math.atan2(end.y-prev.y, end.x-prev.x) * 180 / Math.PI
    group.append(element('path', {d: 'M0 0l-10 -5v10Z', fill: color,
      transform: `translate(${end.x} ${end.y}) rotate(${angle})`}))
  }
  for (const node of root.querySelectorAll('.node[data-id]')) {
    const [x, y, ...breaks] = nodes[node.dataset.id]
    const art = node.querySelector('[data-drawing]')
    art.setAttribute('transform', `translate(${x-43.2} ${y-35.2}) scale(.8)`)
    group.append(art)
    const words = [...node.querySelectorAll('.label tspan')].map(t => t.textContent).join(' ').split(/\s+/)
    for (const [i, length] of [...breaks, words.length].entries()) {
      addText(x, y + 56 + 24*i, words.splice(0, length).join(' '))
    }
  }
  root.querySelector('g.root').replaceWith(group)
  root.setAttribute('viewBox', [0, 0, 640 * scale, height * scale].join(' '))
}
