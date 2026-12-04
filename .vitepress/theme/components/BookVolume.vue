<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRouter, withBase } from 'vitepress'
import bookManifest from '../../../book.manifest.json'

type Locale = 'en' | 'ja'

const props = withDefaults(defineProps<{ locale?: Locale }>(), {
  locale: 'en',
})

type LocalizedTitle = Record<Locale, string>
type BookChapter = { route: string; title: LocalizedTitle }
type BookPart = {
  number: number
  dir: string
  title: LocalizedTitle
  chapters: BookChapter[]
}

const parts = (bookManifest as unknown as { parts: BookPart[] }).parts

/**
 * The volume opens on whichever chapter the manifest lists first, so this object
 * can never disagree with the sidebar or the print order.
 */
const opening = computed(() => ({ part: parts[0], chapter: parts[0].chapters[0] }))
const destination = computed(() => withBase(`/${opening.value.chapter.route}`))

const copy = {
  en: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'System Design',
    titleAccent: 'Patterns',
    subject: 'Distributed systems · Data · ML · AI',
    edition: 'Fieldbook edition',
    hint: 'Open the book',
    insideLabel: (part: string) => `${part} · In this edition`,
    ariaLabel: (title: string) => `Open the fieldbook and begin with ${title}`,
  },
  ja: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'システム設計',
    titleAccent: 'パターン',
    subject: '分散システム · データ · ML · AI',
    edition: 'フィールドブック版',
    hint: '本を開く',
    insideLabel: (part: string) => `${part} · 本編より`,
    ariaLabel: (title: string) => `フィールドブックを開き、${title}から読む`,
  },
} satisfies Record<Locale, {
  kicker: string
  titleLead: string
  titleAccent: string
  subject: string
  edition: string
  hint: string
  insideLabel: (part: string) => string
  ariaLabel: (title: string) => string
}>

const page = computed(() => copy[props.locale])
const openingTitle = computed(() => opening.value.chapter.title[props.locale])
const partLabel = computed(() =>
  props.locale === 'ja'
    ? `第${opening.value.part.number}部`
    : `Part ${opening.value.part.number}`
)

/*
 * Handling. The volume leans toward the pointer and its cloth catches the light
 * where the pointer is; a click swings the front board open before the chapter
 * loads. Both stay off for reduced motion and for touch, where there is no hover
 * to lean toward and a delayed tap would only feel slow.
 */
const router = useRouter()
const stage = ref<HTMLElement | null>(null)
const isOpening = ref(false)
let finePointer = false
let reducedMotion = false
let frame = 0
let openTimer: ReturnType<typeof setTimeout> | undefined

function setLight(x: number, y: number) {
  const el = stage.value
  if (!el) return
  el.style.setProperty('--tilt-x', `${(0.5 - y) * 7}deg`)
  el.style.setProperty('--tilt-y', `${(x - 0.5) * 12}deg`)
  el.style.setProperty('--light-x', `${x * 100}%`)
  el.style.setProperty('--light-y', `${y * 100}%`)
}

function onPointerMove(event: PointerEvent) {
  if (!finePointer || reducedMotion || isOpening.value) return
  const el = stage.value
  if (!el) return
  const box = el.getBoundingClientRect()
  const x = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width))
  const y = Math.min(1, Math.max(0, (event.clientY - box.top) / box.height))
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(() => setLight(x, y))
}

function onPointerLeave() {
  cancelAnimationFrame(frame)
  const el = stage.value
  if (!el) return
  for (const name of ['--tilt-x', '--tilt-y', '--light-x', '--light-y']) {
    el.style.removeProperty(name)
  }
}

// target="_self" keeps VitePress's global link handler off this anchor, so the
// component owns the navigation: modified clicks fall through to the browser, plain
// ones go through the client router, after the board swings open where motion is on.
function onClick(event: MouseEvent) {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
    return
  }
  event.preventDefault()
  if (isOpening.value) return
  if (reducedMotion || !finePointer) {
    router.go(destination.value)
    return
  }
  isOpening.value = true
  openTimer = setTimeout(() => router.go(destination.value), 620)
}

onMounted(() => {
  finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches
  reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
})

onBeforeUnmount(() => {
  cancelAnimationFrame(frame)
  clearTimeout(openTimer)
})
</script>

<template>
  <a
    class="book-object"
    :class="{ 'is-opening': isOpening }"
    :href="destination"
    target="_self"
    :lang="locale"
    :aria-label="page.ariaLabel(openingTitle)"
    @click="onClick"
  >
    <span
      ref="stage"
      class="book-stage"
      @pointermove="onPointerMove"
      @pointerleave="onPointerLeave"
    >
      <span class="book-shadow" aria-hidden="true" />

      <span class="book-volume">
        <!-- Back board, its cut edge, and the cloth over the spine. -->
        <span class="book-back" aria-hidden="true" />
        <span class="board-edge board-edge-back" aria-hidden="true" />
        <span class="book-spine" aria-hidden="true">
          <span class="spine-band" />
          <span class="spine-title">{{ page.titleLead }} <em>{{ page.titleAccent }}</em></span>
          <span class="spine-band" />
        </span>

        <!-- The text block: a stack of leaves seen from the fore-edge and the head. -->
        <span class="block-fore" aria-hidden="true" />
        <span class="block-head" aria-hidden="true" />
        <span class="block-foot" aria-hidden="true" />

        <span class="book-first-page" aria-hidden="true">
          <span class="inside-chapter">{{ page.insideLabel(partLabel) }}</span>
          <strong>{{ openingTitle }}</strong>
          <span class="inside-rule" />
        </span>

        <span class="book-front">
          <span class="cover-face">
            <span class="cover-frame" aria-hidden="true" />
            <span class="cover-kicker">{{ page.kicker }}</span>
            <h1 class="cover-title">
              <span>{{ page.titleLead }}</span>
              <strong>{{ page.titleAccent }}</strong>
            </h1>
            <span class="cover-device" aria-hidden="true">
              <span class="device-rule" />
              <svg viewBox="0 0 120 120" class="device-mark">
                <circle cx="60" cy="60" r="42" class="orbit" />
                <path d="M60 18 L96.4 39 L96.4 81 L60 102 L23.6 81 L23.6 39 Z M60 18 L60 60 L96.4 81 M60 60 L23.6 81" />
                <circle class="node" cx="60" cy="18" r="4.5" />
                <circle class="node" cx="96.4" cy="39" r="4.5" />
                <circle class="node" cx="96.4" cy="81" r="4.5" />
                <circle class="node" cx="60" cy="102" r="4.5" />
                <circle class="node" cx="23.6" cy="81" r="4.5" />
                <circle class="node" cx="23.6" cy="39" r="4.5" />
                <circle class="node core" cx="60" cy="60" r="6" />
              </svg>
              <span class="device-rule" />
            </span>
            <span class="cover-subject">{{ page.subject }}</span>
            <span class="cover-footer">
              <span>{{ page.edition }}</span>
              <span class="cover-open-hint">{{ page.hint }} <b>→</b></span>
            </span>
            <span class="cover-light" aria-hidden="true" />
          </span>

          <span class="board-edge board-edge-front" aria-hidden="true" />

          <span class="cover-inside" aria-hidden="true">
            <span class="inside-mark" />
          </span>
        </span>
      </span>
    </span>
  </a>
</template>

<style scoped>
.book-object {
  /* Board and paper. */
  --cover: #452c25;
  --cover-deep: #2a1a15;
  --cover-ink: #f0e5ce;
  --paper: #efe7d4;
  --paper-deep: #d8cab0;
  --endpaper: #c9b48e;

  /* Geometry: a 193-chapter volume is a thick one. */
  --depth: min(46px, 13.5cqi);
  --board: 3px;
  --square: 4px;

  /* Pose. Pointer handling nudges the tilt and moves the light. */
  --pose-x: -1deg;
  --pose-y: 22deg;
  --tilt-x: 0deg;
  --tilt-y: 0deg;
  --light-x: 26%;
  --light-y: 18%;

  /* Grain: fine fibre specks, a lighter fleck, and slow mottling, all as SVG noise
     so the cloth never shows the repeat of a gradient. */
  --grain-dark: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1.6 0 0 0 -.8'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  --grain-light: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='220'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.75' numOctaves='2' seed='7' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 -1.8 0 0 0 .6'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  --grain-paper: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.6' numOctaves='3' seed='11' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 .35 0 0 0 0 .27 0 0 0 0 .18 .9 0 0 0 -.52'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  --mottle: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='400' height='400'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.011' numOctaves='3' seed='3' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0.55 0 0 0 -.27'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");

  display: block;
  width: 100%;
  max-width: 340px;
  container-type: inline-size;
  color: inherit;
  text-decoration: none;
  -webkit-tap-highlight-color: transparent;
}

:global(.dark) .book-object {
  --cover: #3a251f;
  --cover-deep: #1f1511;
}

.book-object:focus-visible {
  outline: none;
}

.book-object:focus-visible .book-stage {
  outline: 3px solid var(--sdp-accent);
  outline-offset: 10px;
  border-radius: 4px;
}

.book-stage {
  position: relative;
  display: block;
  width: 100%;
  aspect-ratio: 0.72;
  perspective: 1500px;
  perspective-origin: 42% 18%;
}

.book-volume {
  position: absolute;
  inset: 0;
  display: block;
  transform-style: preserve-3d;
  transform:
    rotateX(calc(var(--pose-x) + var(--tilt-x)))
    rotateY(calc(var(--pose-y) + var(--tilt-y)));
  transition: transform 520ms cubic-bezier(0.2, 0.72, 0.18, 1);
}

.book-stage:hover .book-volume {
  transition-duration: 160ms;
}

.book-object:focus-visible .book-volume {
  --pose-y: 19deg;
}

/* Every face of the volume is positioned in its own plane. Depth runs from the back
   board (-depth/2) to the front board (+depth/2). */
.book-back,
.book-spine,
.block-fore,
.block-head,
.block-foot,
.book-first-page,
.book-front,
.board-edge,
.cover-face,
.cover-inside {
  position: absolute;
  display: block;
  box-sizing: border-box;
}

.book-back {
  inset: 0;
  border-radius: 2px 4px 4px 2px;
  background:
    var(--grain-dark),
    linear-gradient(90deg, rgb(0 0 0 / 30%), transparent 12%),
    var(--cover-deep);
  transform: translateZ(calc(var(--depth) / -2));
}

/* The cut edge of a board: grey chipboard under the turned-in cloth. */
.board-edge {
  top: 0;
  bottom: 0;
  left: calc(100% - var(--board) / 2);
  width: var(--board);
  border-radius: 1px;
  background:
    linear-gradient(90deg, var(--cover-deep), var(--cover) 40%, var(--cover-deep));
}

.board-edge-back {
  transform: translateZ(calc(var(--depth) / -2 + var(--board) / 2)) rotateY(90deg);
}

.board-edge-front {
  transform: translateZ(calc(var(--board) / -2)) rotateY(90deg);
}

/* A rounded spine, read from its shading: dark at the joints, lit along the crown. */
.book-spine {
  top: 0;
  bottom: 0;
  left: calc(var(--depth) / -2);
  width: var(--depth);
  background:
    var(--grain-dark),
    linear-gradient(90deg, rgb(0 0 0 / 45%), rgb(255 255 255 / 7%) 45%, rgb(0 0 0 / 40%)),
    var(--cover);
  transform: rotateY(-90deg);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: space-between;
  padding: 18% 0 12%;
  box-sizing: border-box;
  overflow: hidden;
}

.spine-band {
  width: 70%;
  height: 4px;
  border-top: 1px solid #d6a575;
  border-bottom: 1px solid #d6a575;
  opacity: 0.8;
}

/* Spine lettering runs top to bottom, as English-language spines do. */
.spine-title {
  flex: 1;
  display: flex;
  align-items: center;
  margin: 14px 0;
  color: #eadbbd;
  font-family: var(--sdp-font-display);
  font-size: clamp(0.8rem, 4.6cqi, 1rem);
  font-weight: 560;
  letter-spacing: 0.02em;
  white-space: nowrap;
  writing-mode: vertical-rl;
  text-shadow: 0 -1px 0 rgb(0 0 0 / 55%);
}

.spine-title em {
  margin-top: 0.35em;
  color: #dca472;
  font-style: italic;
}

.book-object:lang(ja) .spine-title {
  text-orientation: upright;
  letter-spacing: 0.08em;
}

.book-object:lang(ja) .spine-title em {
  font-style: normal;
}

/* Fore-edge: hundreds of leaves, each a hairline, the stack faintly hollowed where the
   rounding of the spine pulls the middle leaves back. */
.block-fore {
  top: var(--square);
  bottom: var(--square);
  left: calc(100% - var(--square) - (var(--depth) - 2 * var(--board)) / 2);
  width: calc(var(--depth) - 2 * var(--board));
  background:
    linear-gradient(90deg, rgb(70 50 28 / 28%), transparent 18%, transparent 82%, rgb(70 50 28 / 22%)),
    linear-gradient(180deg, rgb(60 44 26 / 14%), transparent 10%, transparent 50%, rgb(60 44 26 / 8%) 75%, rgb(60 44 26 / 20%)),
    repeating-linear-gradient(90deg, rgb(110 88 58 / 26%) 0 0.5px, transparent 0.5px 1.3px, rgb(110 88 58 / 12%) 1.3px 1.7px, transparent 1.7px 2.4px),
    var(--grain-paper),
    var(--paper-deep);
  transform: rotateY(90deg);
}

.block-head,
.block-foot {
  left: 2px;
  right: var(--square);
  height: calc(var(--depth) - 2 * var(--board));
  background:
    linear-gradient(90deg, rgb(70 50 28 / 24%), transparent 10%),
    repeating-linear-gradient(0deg, rgb(110 88 58 / 24%) 0 0.5px, transparent 0.5px 1.3px, rgb(110 88 58 / 10%) 1.3px 1.7px, transparent 1.7px 2.4px),
    var(--paper-deep);
}

.block-head {
  top: calc(var(--square) - (var(--depth) - 2 * var(--board)) / 2);
  transform: rotateX(90deg);
}

.block-foot {
  bottom: calc(var(--square) - (var(--depth) - 2 * var(--board)) / 2);
  transform: rotateX(-90deg);
}

/* The leaf under the front board: the half-title of the chapter the link opens. */
.book-first-page {
  top: var(--square);
  right: var(--square);
  bottom: var(--square);
  left: 2px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 12%;
  color: #3f352a;
  font-family: var(--sdp-font-reading);
  text-align: center;
  background:
    linear-gradient(90deg, rgb(94 70 42 / 22%), rgb(94 70 42 / 6%) 7%, transparent 16%),
    var(--grain-paper),
    var(--paper);
  transform: translateZ(calc(var(--depth) / 2 - var(--board) - 0.5px));
}

.inside-chapter {
  margin-bottom: 14px;
  color: #77634b;
  font-family: var(--sdp-font-ui);
  font-size: 0.6rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}

.book-first-page strong {
  max-width: 12ch;
  font-family: var(--sdp-font-display);
  font-size: clamp(1.4rem, 3.4vw, 2rem);
  font-weight: 560;
  line-height: 1.08;
}

.inside-rule {
  width: 32px;
  height: 1px;
  margin-top: 22px;
  background: #9d6e4a;
}

/* Front board. It hinges at the joint, a few millimetres in from the spine. */
.book-front {
  inset: 0;
  z-index: 3;
  transform-origin: 0 50%;
  transform-style: preserve-3d;
  transform: translateZ(calc(var(--depth) / 2));
  transition: transform 520ms cubic-bezier(0.2, 0.72, 0.18, 1);
}

.book-object:hover .book-front,
.book-object:focus-visible .book-front {
  transform: translateZ(calc(var(--depth) / 2)) rotateY(-16deg);
}

.book-object.is-opening .book-volume {
  --pose-y: 8deg;
  --tilt-x: 0deg;
  --tilt-y: 0deg;
}

.book-object.is-opening .book-front {
  transform: translateZ(calc(var(--depth) / 2)) rotateY(-148deg);
  transition-duration: 640ms;
  transition-timing-function: cubic-bezier(0.55, 0.05, 0.3, 1);
}

.cover-face,
.cover-inside {
  inset: 0;
  overflow: hidden;
  border-radius: 2px 4px 4px 2px;
  backface-visibility: hidden;
  -webkit-backface-visibility: hidden;
}

.cover-face {
  display: grid;
  grid-template-rows: auto auto minmax(0, 1fr) auto auto;
  gap: clamp(12px, 2vw, 18px);
  padding: clamp(24px, 4vw, 36px) clamp(22px, 3.6vw, 32px) clamp(20px, 3.4vw, 28px) clamp(30px, 4.6vw, 40px);
  color: var(--cover-ink);
  /* Bookcloth: fibre specks over a tight plain weave, uneven dyeing, the board rubbed
     paler at its corners, and the round of the spine shading the joint. */
  background:
    var(--grain-light),
    var(--grain-dark),
    repeating-linear-gradient(0deg, rgb(255 255 255 / 3.5%) 0 1px, transparent 1px 2.5px),
    repeating-linear-gradient(90deg, rgb(0 0 0 / 9%) 0 1px, transparent 1px 2.5px),
    radial-gradient(circle at 100% 0, rgb(240 220 190 / 13%), transparent 9%),
    radial-gradient(circle at 100% 100%, rgb(240 220 190 / 13%), transparent 9%),
    linear-gradient(90deg, rgb(0 0 0 / 34%), rgb(255 255 255 / 6%) 2.4%, rgb(0 0 0 / 22%) 5%, rgb(0 0 0 / 4%) 7%, transparent 10%, transparent 94%, rgb(0 0 0 / 18%)),
    var(--mottle),
    var(--cover);
  box-shadow:
    inset 0 1px rgb(255 240 215 / 10%),
    inset 0 -1px rgb(0 0 0 / 30%),
    inset -1px 0 rgb(255 240 215 / 8%);
}

/* A blind-stamped rule: pressed into the cloth, so it is shadow above and light below. */
.cover-frame {
  position: absolute;
  inset: 12px 12px 12px 22px;
  border-radius: 1px;
  box-shadow:
    inset 1px 1px 0 rgb(0 0 0 / 38%),
    inset -1px -1px 0 rgb(255 235 205 / 7%),
    1px 1px 0 rgb(255 235 205 / 7%),
    -1px -1px 0 rgb(0 0 0 / 22%);
  pointer-events: none;
}

/* Raking light that follows the pointer, and a broad sheen that cloth gives back. */
.cover-light {
  position: absolute;
  inset: 0;
  z-index: 2;
  background:
    radial-gradient(circle at var(--light-x) var(--light-y), rgb(255 238 210 / 16%), transparent 45%),
    linear-gradient(115deg, transparent 30%, rgb(255 240 220 / 5%) 46%, transparent 60%);
  mix-blend-mode: soft-light;
  pointer-events: none;
}

.cover-kicker,
.cover-subject,
.cover-footer {
  position: relative;
  z-index: 1;
  font-family: var(--sdp-font-ui);
  font-weight: 650;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  /* Ink stamped into cloth sits a hair below the surface. */
  text-shadow: 0 -1px 0 rgb(0 0 0 / 45%), 0 1px 0 rgb(255 240 215 / 6%);
}

.cover-kicker {
  font-size: clamp(0.54rem, 1.2vw, 0.64rem);
}

.cover-title {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  margin: 0 !important;
  font-family: var(--sdp-font-display);
  font-size: clamp(1.85rem, 4.6vw, 2.7rem);
  font-weight: 520;
  line-height: 0.93;
  letter-spacing: -0.045em;
}

.cover-title > span {
  text-shadow: 0 -1px 0 rgb(0 0 0 / 50%), 0 1px 0 rgb(255 240 215 / 8%);
}

.cover-title strong {
  color: #dca472;
  font: inherit;
  font-style: italic;
}

/* The accent word is stamped in foil: a metallic sweep clipped to the letterforms, its
   bright band riding with the light. Foil sits in a debossed bed, hence the drop shadow. */
@supports ((-webkit-background-clip: text) or (background-clip: text)) {
  .cover-title strong {
    padding: 0 0.08em 0.12em 0;
    color: transparent;
    background:
      linear-gradient(102deg, #b97f4f 0%, #f4d9ad calc(var(--light-x) - 6%), #fff0d4 var(--light-x), #cf9662 calc(var(--light-x) + 18%), #e9c08c 82%, #b98250 100%);
    -webkit-background-clip: text;
    background-clip: text;
    filter: drop-shadow(0 -0.6px 0 rgb(0 0 0 / 55%)) drop-shadow(0 0.6px 0 rgb(255 230 190 / 10%));
  }
}

.book-object:lang(ja) .cover-title {
  font-size: clamp(1.7rem, 4.2vw, 2.4rem);
  line-height: 1.08;
  letter-spacing: -0.04em;
}

.book-object:lang(ja) .cover-title strong {
  font-style: normal;
}

/* Where a plate would sit, a small foil-stamped device: concentric orbits and the
   nodes on them, set between two rules. It takes the free row, centred. */
.cover-device {
  position: relative;
  z-index: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: clamp(12px, 2.4vw, 18px);
  min-height: 0;
}

.device-rule {
  width: 46%;
  height: 4px;
  border-top: 1px solid #c99462;
  border-bottom: 1px solid #c99462;
  opacity: 0.75;
  filter: drop-shadow(0 -0.6px 0 rgb(0 0 0 / 55%));
}

.device-mark {
  width: clamp(70px, 30cqi, 108px);
  height: auto;
  fill: none;
  stroke: #d9a674;
  stroke-width: 1.4;
  filter: drop-shadow(0 -0.7px 0 rgb(0 0 0 / 60%)) drop-shadow(0 0.7px 0 rgb(255 230 190 / 10%));
}

.device-mark .node {
  fill: #e8bd8a;
  stroke: none;
}

.device-mark .orbit {
  stroke-dasharray: 2 3.2;
  opacity: 0.7;
}

.device-mark .core {
  fill: none;
  stroke: #f0cf9f;
  stroke-width: 2;
}

.cover-subject {
  font-size: clamp(0.5rem, 1.1vw, 0.6rem);
  line-height: 1.5;
}

.cover-footer {
  display: flex;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
  font-size: clamp(0.48rem, 1vw, 0.56rem);
}

.cover-open-hint {
  color: #e4ad7b;
}

.cover-open-hint b {
  display: inline-block;
  font-size: 0.85rem;
  transition: transform 180ms ease;
}

.book-object:hover .cover-open-hint b {
  transform: translateX(3px);
}

/* The inside of the board: a pasted-down endpaper with a quiet printed pattern. */
.cover-inside {
  background:
    linear-gradient(270deg, rgb(70 50 31 / 26%), transparent 12%),
    var(--grain-paper),
    radial-gradient(circle at 50% 50%, rgb(110 80 45 / 18%) 0 1px, transparent 1.5px) 0 0 / 9px 9px,
    var(--endpaper);
  box-shadow: inset 0 0 0 var(--square) var(--cover);
  transform: rotateY(180deg);
}

.inside-mark {
  position: absolute;
  inset: 12%;
  border: 1px solid rgb(117 88 54 / 18%);
}

/* Contact shadow on the surface the book rests on: tight under the spine edge, soft
   and wide where the page block throws it. */
.book-shadow {
  position: absolute;
  inset: 4% -2% -3% 6%;
  display: block;
  border-radius: 6px;
  background: rgb(20 12 8 / 46%);
  filter: blur(18px);
  transform: translate(calc(22px - var(--tilt-y) * 1.2), 18px) skewX(-6deg);
  transition: transform 520ms cubic-bezier(0.2, 0.72, 0.18, 1);
}

:global(.dark) .book-shadow {
  background: rgb(0 0 0 / 70%);
}

@media (prefers-reduced-motion: reduce) {
  .book-volume,
  .book-front,
  .book-shadow,
  .cover-open-hint b {
    transition-duration: 1ms;
  }

  .book-object:hover .book-front,
  .book-object:focus-visible .book-front {
    transform: translateZ(calc(var(--depth) / 2));
  }
}

@media (forced-colors: active) {
  .book-object:focus-visible .book-stage {
    outline-color: Highlight;
  }

  .cover-face,
  .book-back {
    border: 2px solid CanvasText;
  }

  .device-mark {
    stroke: CanvasText;
  }
}
</style>
