// Fixed routes for dense graphs. Positions centre either a label or its
// illustration. Word counts specify line breaks in the original node labels.
const layouts = {
  capacity: {
    height: 600,
    illustrated: ['M'],
    nodes: {
      B: [110, 30, 2], L: [515, 30],
      F: [110, 128, 1], Q: [315, 128, 2], U: [515, 128, 1],
      M: [315, 230], P: [315, 364], V: [315, 453, 3],
      S: [315, 558], T: [515, 558, 1],
    },
    paths: {
      'B-F': 'M110 64V94', 'L-U': 'M515 54V94',
      'F-M': 'M110 161V230H260', 'Q-M': 'M315 161V190',
      'U-M': 'M515 161V230H370', 'M-P': 'M315 300V340',
      'P-V': 'M315 387V419', 'V-S': 'M315 487V535',
      'S-T': 'M389 558H451', 'T-U': 'M582 558H620V128H578',
    },
  },
  storage: {
    height: 696,
    illustrated: ['META', 'DATA'],
    nodes: {
      C: [320, 24], FE: [320, 130, 2, 2], LIFE: [90, 130, 2, 2],
      OBS: [544, 130, 2, 1], META: [137, 263, 2], DATA: [445, 263, 1],
      CAT: [83, 446, 1], EV: [254, 446, 1, 1], PLACE: [445, 446, 1],
      FD1: [111, 554, 1], FD2: [320, 554, 1], FD3: [529, 554, 1],
      SCRUB: [320, 664],
    },
    paths: {
      'C-FE': 'M320 46V85', 'FE-OBS': 'M408 130H466',
      'FE-META': 'M320 174V194H164V221', 'LIFE-META': 'M90 174V221',
      'FE-DATA': 'M320 174V194H445V221', 'DATA-PLACE': 'M445 356V412',
      'META-CAT': 'M137 356V380H83V412', 'META-EV': 'M137 356V380H254V401',
      'PLACE-FD1': 'M445 480V502H111V520', 'PLACE-FD2': 'M445 480V502H320V520',
      'PLACE-FD3': 'M445 480V502H529V520',
      'SCRUB-FD1': 'M320 642V615H111V588', 'SCRUB-FD2': 'M320 642V588',
      'SCRUB-FD3': 'M320 642V615H529V588', 'SCRUB-OBS': 'M451 664H627V194H544V174',
    },
  },
  sidecar: {
    height: 730,
    illustrated: ['PEP', 'OUT'],
    headings: { ControlPlane: 126, DataPlane: 390 },
    nodes: {
      INTENT: [126, 91, 2, 2], COMP: [126, 232, 1], DIST: [126, 350, 1],
      STATUS: [126, 500, 2, 2], IN: [390, 91], PEP: [390, 184, 1, 1],
      APP: [390, 358], OUT: [390, 450, 1], DISC: [390, 603, 2, 1],
      REMOTE: [390, 705], ID: [555, 330, 1, 1],
    },
    paths: {
      'INTENT-COMP': 'M126 136V198', 'COMP-DIST': 'M126 266V316',
      'STATUS-COMP': 'M55 500H10V232H49',
      'IN-PEP': 'M390 113V144', 'PEP-APP': 'M390 300V336',
      'APP-OUT': 'M390 380V410', 'OUT-DISC': 'M390 542V558',
      'DISC-REMOTE': 'M390 648V683',
      'DIST-PEP': 'M195 350H266V167H335', 'DIST-OUT': 'M195 350H266V434H335',
      'PEP-STATUS': 'M335 201H231V500H200', 'OUT-STATUS': 'M335 467H231V500H200',
      'ID-PEP': 'M555 285V184H445', 'ID-OUT': 'M555 375V450H445',
    },
  },
}

export function drawLayout(root, element, name) {
  const { height, illustrated, nodes, paths, headings = {} } = layouts[name]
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
    let baseline = y + 7 - 12 * breaks.length
    if (illustrated.includes(node.dataset.id)) {
      const art = node.querySelector('[data-drawing]')
      art.setAttribute('transform', `translate(${x-43.2} ${y-35.2}) scale(.8)`)
      group.append(art)
      baseline = y + 56
    }
    const words = [...node.querySelectorAll('.label tspan')].map(t => t.textContent).join(' ').split(/\s+/)
    for (const [i, length] of [...breaks, words.length].entries()) {
      addText(x, baseline + 24*i, words.splice(0, length).join(' '))
    }
  }
  root.querySelector('g.root').replaceWith(group)
  root.setAttribute('viewBox', [0, 0, 640 * scale, height * scale].join(' '))
}
