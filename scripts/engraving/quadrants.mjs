// Treat a quadrant plot like a survey plate. Keep each point at its original
// coordinates and put its description in a numbered key below the axes.
export function drawMatrix(root, element) {
  const points = [...root.querySelectorAll('.data-point')]
  const boxes = [...root.querySelectorAll('.quadrant rect')]
  const plot = element('g', { 'data-drawing': 'survey' })
  const x = Math.min(...boxes.map(box => +box.getAttribute('x')))
  const y = Math.min(...boxes.map(box => +box.getAttribute('y')))
  const w = +boxes[0].getAttribute('width') * 2
  const h = +boxes[0].getAttribute('height') * 2
  const title = root.querySelector('.title text')?.textContent
  const axes = [...root.querySelectorAll('.labels text')].map(t => t.textContent)
  const headings = [...root.querySelectorAll('.quadrant text')].map(t => t.textContent)
  root.querySelector('.main').replaceWith(plot)
  const bottom = 628 + Math.ceil(points.length / 2) * 34
  root.setAttribute('viewBox', `0 0 760 ${bottom}`)
  function text(label, x, y, size, anchor = 'middle') {
    const t = element('text', { x, y, 'font-size':size, 'text-anchor':anchor })
    t.textContent = label
    plot.append(t)
    return t
  }
  text(title, 380, 28, 24).setAttribute('font-weight', 'bold')
  plot.append(element('rect', { x:64, y:54, width:668, height:500, fill:'none', stroke:'var(--ink)' }))
  for (let i=0; i<=20; i++) {
    const a=64 + i*33.4, b=54 + i*25
    plot.append(element('path', {
      d: `M${a} 54v7M${a} 554v-7M64 ${b}h7M732 ${b}h-7`,
      stroke:'var(--rule)', fill:'none',
    }))
  }
  plot.append(element('path', {
    d:'M398 54V554M64 304H732', stroke:'var(--stream)', 'stroke-dasharray':'5 3',
  }))
  for (const [i, label] of axes.entries()) {
    if (i<2) text(label, i ? 565 : 231, 579, 16)
    else text(label, 0, 0, 15).setAttribute('transform', `translate(39 ${i===2?429:179}) rotate(-90)`)
  }
  headings.forEach((label, i) => {
    text(label, [565,231,231,565][i], i<2?81:538, 16).setAttribute('font-weight','bold')
  })
  function mark(a,b,index) {
    plot.append(element('circle', {cx:a, cy:b, r:10, fill:'var(--leaf)', stroke:'var(--accent)', 'stroke-width':1.4}))
    text(String(index+1), a, b+4, 13)
  }
  points.forEach((point,i) => {
    const dot=point.querySelector('circle')
    mark(64 + (+dot.getAttribute('cx') - x)*668/w, 54 + (+dot.getAttribute('cy') - y)*500/h, i)
    const a=76+334*(i%2), b=618+34*Math.floor(i/2)
    mark(a,b,i)
    text(point.querySelector('text').textContent, a+19, b+6, 17, 'start')
  })
}
