// Each study occupies a 108 × 88 drawing area. Reuse the same projection,
// engraved surfaces and pen weights for components in different chapters.
const repeat = (count, draw) => Array.from({ length: count }, (_, i) => draw(i)).join('')
const use = (id, transform = '') => `<use href="#cut-${id}" transform="${transform}"/>`
const row = (n, dx, dy, body) => repeat(n, i => `<g transform="translate(${dx*i} ${dy*i})">${body}</g>`)
const radial = (n, body) => repeat(n, i => `<g transform="rotate(${i * 360 / n})">${body}</g>`)
const ribs = (n, d, x, y, height) => `<path class="hair" d="${repeat(n, i => `M${x+i*d} ${y}v${height}`)}"/>`
const ink = 'var(--ink)'
const copper = 'var(--accent)'
const green = 'var(--stream)'
const hatch = 'url(#cut-hatch)'
const paper = 'var(--leaf)'
const shade = 'var(--wash)'

export const textures = `
  <pattern id="cut-hatch" width="3.2" height="3.2" patternUnits="userSpaceOnUse">
    <path d="M0 3.2L3.2 0" fill="none" stroke="var(--muted)" stroke-width=".65"/>
  </pattern>
  <pattern id="cut-grid" width="3" height="3" patternUnits="userSpaceOnUse">
    <circle cx="1" cy="1" r=".82" stroke="none" fill="${ink}"/>
  </pattern>`

const cabinet = `
  <path d="M8 71L72 58L103 69L38 85Z" fill="${hatch}" stroke="none"/>
  <path d="M16 14L74 4L94 14V69L36 81L16 70Z"/>
  <path d="M16 14L36 25V81L16 70Z" fill="${hatch}"/>
  <path d="M36 25L94 14M19 20L32 27V75L19 68Z" class="hair"/>
  <path d="M28 15L71 7L83 13L40 21Z" fill="${hatch}"/>
  <path d="M21 25L30 30V42L21 37Z" fill="url(#cut-grid)"/>
  <g transform="matrix(1 -.2 0 1 36 25)">
    <path d="M3 3H55V52H3Z" fill="${shade}"/>
    ${row(5, 0, 9.5, `<rect x="5" y="5" width="48" height="8" rx=".8"/>
      <path d="M8 7H36V11H8Z" fill="url(#cut-grid)" stroke-width=".6"/>
      <path d="M40 9H44" stroke="${green}" stroke-width="2"/><circle cx="49" cy="9" r="1.5" stroke="none" fill="${copper}"/>`)}
  </g>`

const terminal = `
  <path d="M6 73L77 60L104 73L38 86Z" fill="${hatch}" stroke="none"/>
  <path d="M42 54L41 64L28 69L51 75L79 69L63 65V54Z"/>
  <path d="M42 57L42 65L62 69V55Z" fill="${hatch}"/>
  <path d="M10 9L18 6L97 12V59L90 63L10 56Z"/>
  <path d="M10 9L90 15V63L97 59V12L90 15" fill="${hatch}"/>
  <g transform="matrix(1 .08 0 1 15 14)">
    <rect width="70" height="34" fill="${shade}"/>
    <path d="M5 6L10 10L5 14M14 14H24" class="accent-line"/>
    <path d="M6 21H40M6 25H32M6 29H45" class="hair"/>
    <path d="M49 22L54 15L58 17L65 6" class="green-line"/>
    <circle cx="66" cy="38" r="1.6" fill="${green}" stroke="none"/>
  </g>
  <path d="M17 65L77 71L88 81L25 76Z" fill="url(#cut-grid)"/> `

const sheet = `
  <path d="M20 6H69L84 21V80H20Z" transform="translate(4 3)" fill="${hatch}"/>
  <path d="M20 6H69L84 21V80H20Z"/><path d="M69 6V21H84Z" fill="${hatch}"/>
  <path d="M28 17H56M28 21H44" class="accent-line"/>
  <path d="M28 30H75M28 34H69M28 38H75M28 42H63M28 52H73M28 56H66M28 60H73M28 69H54" class="hair"/>`

const gear = `
  <g stroke="${ink}" transform="translate(54 44)">
    ${radial(12, '<path d="M-5-27L-4-36H4L5-27Z"/>')}
    <circle r="29" fill="${hatch}"/><circle r="24"/>
    ${radial(6, `<path d="M-4-20Q0-22 4-20L2-10H-2Z" fill="${shade}"/>`)}
    <circle r="9" fill="${copper}"/><circle r="4"/>
  </g>`

const clock = `
  <circle cx="57" cy="46" r="36" fill="${hatch}"/>
  <g transform="translate(52 42)"><circle r="36"/><circle r="32" fill="${shade}"/>
    ${radial(60, '<path d="M0-29V-27" class="hair"/>')}
    ${radial(12, '<path d="M0-29V-23"/>')}
    <path d="M-13-12L0 0L14-20" stroke-width="2.6" fill="none"/>
    <path d="M-5-5L18 16" class="accent-line"/><circle r="3" fill="${copper}"/>
  </g>`

const journal = `
  <path d="M11 22L67 7L97 24V65L42 81L11 63Z" fill="${hatch}"/>
  <path d="M11 22L67 7L97 24L41 39Z" fill="${shade}"/>
  <path d="M41 39L97 24V65L41 81Z"/>
  <g transform="matrix(1 -.28 0 1 41 39)">
    ${row(5, 0, 8, `<path d="M2 5H53" class="hair"/><path d="M8 2H17" class="green-line"/>`)}
    <path d="M39 0H47V27L43 22L39 27Z" fill="${copper}"/>
  </g>
  <path d="M28 22L65 12L77 18L40 29Z"/>`

const drawings = {
  breaker: `
    <path d="M7 56L80 43L101 56V67L28 82L7 68Z" fill="${hatch}"/>
    <path d="M7 56L80 43L101 56L28 71Z"/>
    ${row(2,46,-8,`<ellipse cx="30" cy="56" rx="11" ry="5" fill="${shade}"/>
      <path d="M24 37V55Q30 60 36 55V37Z" fill="${hatch}"/><ellipse cx="30" cy="37" rx="6" ry="3"/>`)}
    <path d="M30 37L67 8" stroke-width="6"/><path d="M30 37L67 8" class="accent-line"/>
    <path d="M70 18L65 24M76 22V14M82 18L87 12" class="green-line"/>`,
  site: `
    <path d="M5 68L64 52L103 64L43 83Z" fill="${hatch}"/>
    <path d="M12 30L67 13L96 26V63L41 78L12 65Z"/>
    <path d="M12 30L41 44V78L12 65Z" fill="${hatch}"/>
    <path d="M41 44L96 26M23 30L66 17L85 26L42 39Z" class="hair"/>
    <g transform="matrix(1 -.31 0 1 46 48)">
      ${row(5,9,0,`<rect width="6" height="22" fill="url(#cut-grid)"/>`)}
      <path d="M0 25H42" class="accent-line"/>
    </g>
    <path d="M52 27V9M47 13Q44 8 47 4M57 13Q60 8 57 4" class="green-line"/>`,
  code: `
    <rect x="11" y="13" width="87" height="65" fill="${hatch}"/>
    <rect x="7" y="9" width="87" height="65"/>
    <path d="M7 20H94M22 20V74" class="hair"/>
    ${row(6,0,8,'<path d="M12 26H17M27 26H40" class="hair"/>')}
    <path d="M54 35L44 46L54 57M76 35L86 46L76 57" class="green-line"/>
    <path d="M70 30L59 62" class="accent-line"/>`,
  money: `
    ${row(5,0,-10,`<path d="M13 57V66A28 9 0 0 0 69 66V57Z" fill="${hatch}"/>
      <ellipse cx="41" cy="57" rx="28" ry="9"/>`)}
    <circle cx="72" cy="56" r="26" fill="${hatch}"/>
    <circle cx="70" cy="56" r="23"/><circle cx="70" cy="56" r="19" fill="${shade}"/>
    <path d="M70 40V72M78 48C64 37 53 53 70 56C87 59 76 74 61 63" class="accent-line"/>`,
  index: `
    ${row(4,-5,9,`<path d="M22 20L47 20L52 13H71L76 20H97V49H22Z"/>
      <path d="M29 27H86M29 32H68M29 37H79" class="hair"/>
      <path d="M55 17H68" class="green-line"/>`)}
    <path d="M7 54H83V80H7Z" fill="${hatch}"/><rect x="29" y="59" width="32" height="14"/>
    <path d="M34 66H56" class="accent-line"/>`,
  tape: `
    <path d="M13 39H95V76H13Z" fill="${hatch}"/>
    ${row(2,46,0,`<circle cx="31" cy="35" r="21"/><circle cx="31" cy="35" r="17" fill="${shade}"/>
      <g transform="translate(31 35)">${radial(5,`<circle cy="-11" r="4" fill="${ink}"/>`)}</g>
      <circle cx="31" cy="35" r="4" fill="${copper}"/>`)}
    <path d="M31 56L54 69L77 56" class="green-line"/><circle cx="54" cy="68" r="4"/>`,
  envelopeStack: use('mail','translate(-2 -4) scale(.8)') + use('mail','translate(25 20) scale(.82)'),
  codebook: use('journal','translate(-6 -1) scale(.9)') + use('gear','translate(48 38) scale(.51)'),
  scope: use('monitor','translate(-4 0) scale(.86)') + use('clock','translate(46 36) scale(.56)'),
  sandbox: `
    <path d="M8 28L55 7L100 26V59L54 82L8 62Z" fill="${hatch}"/>
    <path d="M8 28L55 7L100 26L54 48Z"/>
    <path d="M54 48L100 26V59L54 82Z" fill="${shade}"/>
    <path d="M39 14L83 34V51L74 55V38L30 18Z" fill="${copper}"/>
    <path d="M61 67L90 53M61 71L79 62" class="hair"/>`,
  view: `
    <rect x="12" y="14" width="85" height="62" fill="${hatch}"/>
    <rect x="8" y="10" width="85" height="62"/>
    <path d="M13 65L36 33L52 53L64 39L88 65Z" fill="${shade}"/>
    <circle cx="67" cy="25" r="7" fill="${copper}"/>
    <path d="M44 27L44 53L64 40Z" fill="${green}"/>`,
  flag: `
    <path d="M12 76L36 66L61 76L36 83Z" fill="${hatch}"/>
    <path d="M33 8H38V75H33Z"/><circle cx="35" cy="8" r="4" fill="${copper}"/>
    <path d="M38 14Q53 6 65 15T96 16L90 31L96 45Q79 54 65 45T38 44Z" fill="${shade}"/>
    <path d="M49 28L59 36L74 23" class="green-line"/>`,
  stack: `
    ${row(4,0,-12,`<path d="M9 61L63 47L99 60V66L45 80L9 67Z" fill="${hatch}"/>
      <path d="M9 61L63 47L99 60L45 74Z"/>
      <path d="M45 74L99 60V66L45 80Z" fill="${shade}"/>`)}
    <path d="M28 25L60 17M37 28L69 20M46 31L78 23" class="green-line"/>`,
  signal: `
    <path d="M24 80L54 23L84 80M35 59H73L43 45H65L35 59L76 75H32L73 59" fill="none"/>
    ${[12,21,30].map(r=>`<path d="M${54-r} ${24-r*.65}q${-r*.5} ${r*.65} 0 ${r*1.3}M${54+r} ${24-r*.65}q${r*.5} ${r*.65} 0 ${r*1.3}" class="green-line"/>`).join('')}
    <circle cx="54" cy="24" r="6" fill="${copper}"/>`,
  rack: cabinet, terminal, sheet, gear, clock, journal,
  fleet: use('rack','translate(0 1) scale(.71)') + use('rack','translate(32 24) scale(.71)'),
  worker: use('rack','translate(-6 0) scale(.88)') + use('gear','translate(44 34) scale(.59)'),
  browser: `
    <path d="M8 14H101V79H8Z" fill="${hatch}"/><rect x="5" y="10" width="92" height="65" rx="3"/>
    <path d="M5 23H97M29 17H90" class="hair"/>
    ${row(3,6,0,`<circle cx="11" cy="17" r="1.7" fill="${copper}" stroke="none"/>`)}
    <path d="M12 30H39V66H12Z" fill="${hatch}"/>
    <path d="M46 32H89M46 38H80M46 44H86" class="hair"/>
    <path d="M47 54H71V65H47Z" fill="${green}"/>`,
  phone: `
    <rect x="36" y="7" width="42" height="77" rx="6" fill="${hatch}"/>
    <rect x="31" y="4" width="42" height="77" rx="6"/>
    <rect x="35" y="14" width="34" height="56" fill="${shade}"/>
    <path d="M46 9H58M40 50H64M40 55H61M40 60H55" class="hair"/>
    <path d="M41 31Q52 20 63 31M45 35Q52 28 59 35M49 39Q52 36 55 39" class="green-line"/>
    <circle cx="52" cy="75" r="2"/>`,
  database: `
    <ellipse cx="57" cy="73" rx="40" ry="10" fill="${hatch}" stroke="none"/>
    ${row(3,0,-18,`<path d="M19 52V69A35 10 0 0 0 89 69V52Z"/>
      <path d="M19 52V69Q20 75 37 78V60Z" fill="${hatch}" stroke="none"/>
      <ellipse cx="54" cy="52" rx="35" ry="10" fill="${shade}"/>
      <path d="M42 70Q55 72 66 70" class="hair"/>
      <circle cx="78" cy="68" r="2.4" fill="${copper}" stroke="none"/>`)}
    <ellipse cx="54" cy="16" rx="25" ry="6" fill="${hatch}"/>
    <ellipse cx="54" cy="16" rx="9" ry="2.8"/>`,
  cache: `
    ${row(3,0,-18,`<path d="M10 58L68 42L98 54V63L41 80L10 68Z"/>
      <path d="M10 58L41 70L98 54M41 70V80" class="hair"/>
      <path d="M12 60L39 71V78L12 67Z" fill="${hatch}"/>
      <path d="M48 73L72 66" class="green-line"/>`)}
    <path d="M37 24L61 13L56 20L73 19L44 30L50 23Z" fill="${copper}" stroke="none"/>`,
  chip: `
    <g transform="translate(54 44) rotate(-12)">
      ${radial(4, ribs(10,5,-22,-35,9))}
      <rect x="-28" y="-28" width="56" height="56" fill="${hatch}"/>
      <rect x="-22" y="-22" width="44" height="44"/>
      ${row(3,0,12, row(3,12,0,`<rect x="-17" y="-17" width="10" height="10" fill="${green}"/>`))}
      <circle cx="-24" cy="-24" r="2" fill="${copper}"/>
    </g>`,
  network: `
    <circle cx="54" cy="43" r="36" fill="${shade}"/>
    <g transform="rotate(-20 54 43)" class="hair">
      <ellipse cx="54" cy="43" rx="15" ry="36"/><ellipse cx="54" cy="43" rx="28" ry="36"/>
      <ellipse cx="54" cy="43" rx="36" ry="12"/><path d="M18 43H90M54 7V79M25 22Q54 36 83 22M25 64Q54 50 83 64"/>
    </g>
    <path d="M20 55Q-1 35 33 21T91 28Q109 46 62 61T20 55" class="accent-line"/>
    <circle cx="33" cy="21" r="4" fill="${copper}"/><circle cx="62" cy="61" r="4" fill="${green}"/>`,
  switch: `
    <path d="M6 35L73 19L102 34V51L35 69L6 52Z"/>
    <path d="M6 35L35 51L102 34M35 51V69" class="hair"/>
    <path d="M6 35L35 51V68L6 52Z" fill="${hatch}"/>
    <g transform="matrix(1 -.26 0 1 39 54)">
      ${row(6,10,0,`<path d="M0 0H7V7H0Z" fill="${ink}"/><path d="M0 10H6" class="green-line"/>`)}
      <path d="M3 3C3 23 14 29 38 29H62M24 3C24 19 39 22 62 22" class="accent-line"/>
    </g><path d="M26 35L69 25L81 31L38 41Z" fill="${hatch}"/>`,
  gateway: `
    <path d="M9 74H100V80H9Z" fill="${hatch}"/>
    <path d="M16 74V36A38 30 0 0 1 92 36V74H75V37A21 16 0 0 0 33 37V74Z" fill="${shade}"/>
    <path d="M22 74V36A32 25 0 0 1 86 36V74M16 36H33M75 36H92M16 48H33M75 48H92M16 60H33M75 60H92M28 15L39 26M80 15L69 26M48 6L51 21M60 6L57 21" class="hair"/>
    <path d="M9 55H64M54 46L64 55L54 64" class="accent-line"/>`,
  balance: `
    <path d="M8 62L27 25L46 62M62 62L81 25L100 62" class="hair"/>
    <path d="M52 14H56V71H52Z"/><path d="M29 77L54 64L79 77Z" fill="${hatch}"/>
    <path d="M14 62Q27 81 40 62ZM68 62Q81 81 94 62Z" fill="${green}"/>
    <path d="M8 62H46M62 62H100M20 25H88" stroke-width="2"/>
    <circle cx="54" cy="24" r="5" fill="${copper}"/>`,
  lock: `
    <path d="M33 42V27A21 21 0 0 1 75 27V42H67V27A13 13 0 0 0 41 27V42Z" fill="${hatch}"/>
    <path d="M24 36H83V77H24Z" transform="translate(4 4)" fill="${hatch}"/>
    <rect x="22" y="35" width="60" height="42" rx="3"/>
    ${ribs(5,2,26,38,36)}${ribs(5,2,69,38,36)}
    <circle cx="52" cy="55" r="14" fill="${shade}"/>
    <path d="M50 56A5 5 0 1 1 54 56L56 64H48Z" fill="${copper}"/>`,
  shield: `
    <path d="M54 5L88 17Q90 62 54 82Q18 62 20 17Z" fill="${hatch}"/>
    <path d="M54 11L82 21Q82 57 54 75Q26 57 26 21Z"/>
    <path d="M54 11V75Q26 57 26 21Z" fill="${shade}"/>
    <path d="M37 39L49 51L71 28" class="green-line" style="stroke-width:4"/>`,
  queue: `
    <path d="M7 56L80 34L103 51L30 75Z" fill="${hatch}"/>
    ${row(5,-15,4.6,`<path d="M71 17L76 15L99 30V50L93 52L71 37Z"/>
      <path d="M71 17L93 32L99 30M93 32V52" class="hair"/>
      <path d="M74 24L89 34M74 29L85 37" class="accent-line"/>`)}
    <path d="M24 70L99 47V57L24 81Z" fill="${shade}"/>
    <path d="M28 75L92 55" class="green-line"/>`,
  mail: `
    <path d="M14 30L54 6L94 30V76H14Z" fill="${hatch}"/>
    <rect x="22" y="13" width="64" height="48"/>
    <path d="M29 22H78M29 27H65M29 32H72" class="hair"/>
    <path d="M14 30L54 55L94 30V76H14Z" fill="${shade}"/>
    <path d="M14 76L47 50H61L94 76Z"/><circle cx="54" cy="53" r="8" fill="${copper}"/>
    <circle cx="54" cy="53" r="5" fill="none" stroke="${paper}"/>`,
  monitor: `
    <rect x="7" y="13" width="94" height="64" fill="${hatch}"/>
    <rect x="10" y="16" width="88" height="55"/>
    ${ribs(10,7,17,20,45)}
    ${row(6,0,8,'<path d="M14 22H82" class="hair"/>')}
    <path d="M12 48H30L35 40L42 61L49 22L57 53L64 42L70 48H81" class="accent-line" style="stroke-width:3"/>
    <circle cx="90" cy="28" r="4" fill="${green}"/><circle cx="90" cy="43" r="4"/>
    <path d="M85 57H95M85 61H95M85 65H95" class="hair"/>`,
  search: use('sheet','translate(0 7) scale(.83)') + `
    <path d="M70 56L92 77" stroke-width="9"/><path d="M70 56L92 77" stroke="${copper}" stroke-width="5"/>
    <circle cx="58" cy="42" r="22" fill="${hatch}"/><circle cx="58" cy="42" r="18"/>
    <path d="M46 35H70M43 40H62M44 50H67" class="hair"/><path d="M43 45H65" class="accent-line"/>`,
  write: sheet + `
    <path d="M40 66L47 48L85 10L97 22L59 60Z" fill="${shade}"/>
    <path d="M47 48L59 60M52 53L90 15M56 57L94 19M79 16L91 28" class="hair"/>
    <path d="M40 66L43 58L48 63Z" fill="${ink}"/>`,
  verify: sheet + `
    <circle cx="78" cy="59" r="19" fill="${green}"/><circle cx="78" cy="59" r="15" stroke="${paper}" fill="none"/>
    <path d="M69 59L76 66L87 52" stroke="${paper}" stroke-width="3" fill="none"/>`,
  model: `
    <path d="M11 33L54 5L97 33L95 62L54 83L11 62Z" fill="${shade}"/>
    <path d="M11 33L54 57L97 33V62L54 83L11 62Z" fill="${hatch}"/>
    <path d="M11 43L54 67L97 43M11 53L54 76L97 53M54 57V83" class="hair"/>
    ${[20,34,48].map(y=>`<path d="M32 ${y}L54 15L76 ${y}L54 44ZM32 ${y}L54 29L76 ${y}" class="hair"/>`).join('')}
    ${row(3,0,14,`<circle cx="32" cy="20" r="3" fill="${green}"/><circle cx="54" cy="15" r="4" fill="${copper}"/><circle cx="76" cy="20" r="3" fill="${green}"/>`)}`,
  tools: use('gear','translate(18 6) scale(.9)') + `
    <path d="M11 69L48 32Q43 10 63 8L56 20L65 28L79 18Q80 39 59 40L23 80Q12 84 11 69Z"/>
    <path d="M25 67L53 38" class="accent-line"/><circle cx="19" cy="73" r="3"/>`,
  user: `
    <ellipse cx="54" cy="44" rx="34" ry="39" fill="${hatch}"/>
    <path d="M29 68Q30 56 46 50L46 44Q39 38 39 25Q40 13 54 13Q68 13 69 25Q69 38 62 44V50Q78 56 79 68Q55 93 29 68Z"/>
    <path d="M39 28Q40 12 54 13Q67 13 69 28Q61 27 57 21Q52 27 39 28Z" fill="${shade}"/>
    <path d="M46 50L54 58L62 50M43 52L49 64L54 58L59 64L65 52M54 58V80" class="hair"/>
    <path d="M37 69H44M63 69H70" class="green-line"/>`,
  calendar: `
    <path d="M15 16H96V79H15Z" fill="${hatch}"/><rect x="11" y="13" width="81" height="61"/>
    <path d="M11 13H92V28H11Z" fill="${green}"/>
    ${row(6,12,0,'<rect x="19" y="8" width="4" height="12" rx="2"/>')}
    ${row(3,0,13,row(6,12,0,`<path d="M17 33H25V41H17Z" fill="${shade}" stroke-width=".7"/>`))}
    <path d="M53 46H61V54H53Z" fill="${copper}"/>`,
  decision: `
    <path d="M54 5L100 44L54 83L8 44Z" fill="${hatch}"/>
    <path d="M54 11L93 44L54 77L15 44Z"/>
    <path d="M54 64V47L37 30M37 42V30H49" class="green-line"/>
    <path d="M54 47L71 30M59 30H71V42" class="accent-line"/>`,
  alarm: `
    <path d="M16 66H92V79H16Z" fill="${hatch}"/>
    <path d="M29 64V43A25 25 0 0 1 79 43V64Z" fill="${shade}"/>
    <path d="M36 58V42Q36 28 51 24M72 58V42Q72 31 64 28" class="hair"/>
    <path d="M46 64V47A8 8 0 0 1 62 47V64Z" fill="${copper}"/>
    <path d="M54 2V12M15 13L26 24M4 39H18M93 13L82 24M104 39H90" class="accent-line"/>`,
  deploy: use('gear','translate(40 31) scale(.61)') + `
    <path d="M11 28L40 12L70 27L40 44Z" fill="${shade}"/>
    <path d="M11 28V60L40 76V44Z" fill="${hatch}"/><path d="M40 76V44L70 27V59Z"/>
    <path d="M22 22L50 37V49L59 44V32L31 17Z" fill="${copper}"/>
    <path d="M45 63L63 53M45 68L56 62" class="hair"/>`,
  pipeline: `
    <path d="M12 51H96V68H12Z" fill="${hatch}"/>
    ${row(6,14,0,`<circle cx="19" cy="59" r="6"/><circle cx="19" cy="59" r="2" fill="${green}"/>`)}
    ${row(3,29,0,`<path d="M13 28H36V50H13Z"/><path d="M21 28H27V37H21Z" fill="${copper}"/>
       <path d="M17 42H30M17 46H26" class="hair"/>`)}
    <path d="M15 68V79M92 68V79M10 79H21M87 79H98M28 15H80M72 8L80 15L72 22" class="green-line"/>`,
  filter: `
    <path d="M11 20L46 58V81L62 72V58L97 20Z" fill="${hatch}"/>
    <path d="M30 20L51 58V78L59 74V58L82 20Z" stroke="none"/>
    <ellipse cx="54" cy="20" rx="43" ry="13" fill="${shade}"/>
    ${row(6,11,0,`<circle cx="26" cy="21" r="3" fill="${green}"/>`)}
    <path d="M46 58H62" class="accent-line"/>`,
  retry: use('clock','translate(16 14) scale(.68)') + `
    <path d="M22 25A38 38 0 0 1 91 51M85 44L91 52L99 45" class="accent-line"/>
    <path d="M85 65A38 38 0 0 1 16 37M9 43L16 36L24 44" class="green-line"/>`,
  fork: `
    <path d="M20 66V21M20 44H54Q79 44 79 21M54 44Q79 44 79 66" class="green-line"/>
    ${[20,79].map(x=>[18,69].map(y=>`<circle cx="${x}" cy="${y}" r="11" fill="${hatch}"/><circle cx="${x}" cy="${y}" r="6"/>`).join('')).join('')}
    <path d="M54 33L65 44L54 55L43 44Z" fill="${copper}"/>`,
}

// Mechanical flags express state without inventing numerical measurements.
for (const [phase, sign] of Object.entries({
  waiting: '<path d="M44 31H64L44 53H64Z"/>',
  running: '<path d="M47 30L65 42L47 54Z"/>',
  stopped: '<path d="M44 32H64V52H44Z"/>',
  passed: '<path d="M42 43L51 52L67 32" fill="none" stroke-width="4"/>',
  failed: '<path d="M44 32L64 52M44 52L64 32" stroke-width="4"/>',
})) {
  const color = ['failed','stopped'].includes(phase) ? copper : green
  drawings[phase] = `<path d="M24 76H84L91 82H17Z" fill="${hatch}"/>
    <circle cx="54" cy="42" r="35" fill="${hatch}"/><circle cx="54" cy="42" r="30"/>
    <g transform="translate(54 42)">${radial(24,'<path d="M0-28V-24" class="hair"/>')}</g>
    <circle cx="54" cy="42" r="20" fill="${shade}"/>
    <g fill="${color}" stroke="${color}">${sign}</g>`
}

export const cuts = drawings
