<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import bookManifest from '../../../book.manifest.json'

type Locale = 'en' | 'ja'
type LocalizedTitle = Record<Locale, string>
type BookChapter = { route: string; title: LocalizedTitle }
type BookPart = { number: number; dir: string; title: LocalizedTitle; chapters: BookChapter[] }

const props = defineProps<{ locale: Locale }>()
const emit = defineEmits<{ close: [] }>()

const parts = (bookManifest as unknown as { parts: BookPart[] }).parts
const CHAPTERS_PER_LEAF = 10

const copy = {
  en: {
    dialog: 'System Design Patterns, opened as a book',
    kicker: 'Architecture Fieldbook',
    titleLead: 'System Design',
    titleAccent: 'Patterns',
    byline: 'Distributed systems · Data · ML · AI',
    edition: (p: number, c: number) => `Fieldbook edition · ${p} parts · ${c} chapters`,
    contents: 'Contents',
    part: (n: number) => `Part ${n}`,
    chapters: (n: number) => `${n} chapters`,
    continued: 'continued',
    notes: 'Notes',
    prev: 'Previous page',
    next: 'Next page',
    close: 'Close book',
    hint: 'Drag a page corner, swipe, or use the arrow keys · Esc to close',
    end: 'End of the book',
  },
  ja: {
    dialog: 'システム設計パターンを本として開く',
    kicker: 'Architecture Fieldbook',
    titleLead: 'システム設計',
    titleAccent: 'パターン',
    byline: '分散システム · データ · ML · AI',
    edition: (p: number, c: number) => `フィールドブック版 · 全${p}部 · ${c}章`,
    contents: '目次',
    part: (n: number) => `第${n}部`,
    chapters: (n: number) => `${n}章`,
    continued: '続き',
    notes: 'ノート',
    prev: '前のページ',
    next: '次のページ',
    close: '本を閉じる',
    hint: 'ページの角をドラッグ、スワイプ、または矢印キーでめくる · Escで閉じる',
    end: '奥付',
  },
}
const t = computed(() => copy[props.locale])
const chapterTotal = parts.reduce((sum, p) => sum + p.chapters.length, 0)

/*
 * The leaves, in print order. page-flip shows leaf 0 alone (the front board), then
 * spreads (1,2), (3,4)...: odd leaves are versos on the left, even leaves rectos on
 * the right. Every part opener is placed on a verso so its chapter list faces it, and
 * the count is kept even so the back board closes the book alone.
 */
type Entry = { number: string; title: string; href: string }
type Leaf =
  | { kind: 'front' | 'back' | 'endpaper' | 'blank' }
  | { kind: 'title' }
  | { kind: 'contents'; items: { number: number; title: string; leaf: number }[] }
  | { kind: 'opener'; part: BookPart }
  | { kind: 'list'; part: BookPart; entries: Entry[]; continued: boolean }
  | { kind: 'notes'; part: BookPart }

const leaves = computed<Leaf[]>(() => {
  const out: Leaf[] = [{ kind: 'front' }, { kind: 'endpaper' }, { kind: 'title' }]
  const contentsAt = out.length
  out.push({ kind: 'contents', items: [] }, { kind: 'contents', items: [] })
  const openerLeaf = new Map<number, number>()

  for (const part of parts) {
    if (out.length % 2 === 0) out.push({ kind: 'blank' })
    openerLeaf.set(part.number, out.length)
    out.push({ kind: 'opener', part })
    const entries = part.chapters.map((c, i) => ({
      number: `${part.number}.${i + 1}`,
      title: c.title[props.locale],
      href: withBase(`/${c.route}`),
    }))
    for (let i = 0; i < entries.length; i += CHAPTERS_PER_LEAF) {
      out.push({ kind: 'list', part, entries: entries.slice(i, i + CHAPTERS_PER_LEAF), continued: i > 0 })
    }
    if (out.length % 2 === 0) out.push({ kind: 'notes', part })
  }

  if (out.length % 2 === 1) out.push({ kind: 'blank' })
  out.push({ kind: 'endpaper' }, { kind: 'back' })

  const items = parts.map((p) => ({
    number: p.number,
    title: p.title[props.locale],
    leaf: openerLeaf.get(p.number) ?? 0,
  }))
  const half = Math.ceil(items.length / 2)
  out[contentsAt] = { kind: 'contents', items: items.slice(0, half) }
  out[contentsAt + 1] = { kind: 'contents', items: items.slice(half) }
  return out
})

function isHard(leaf: Leaf) {
  return leaf.kind === 'front' || leaf.kind === 'back'
}

function runningHead(leaf: Leaf) {
  if (leaf.kind === 'list' || leaf.kind === 'notes') {
    return `${t.value.part(leaf.part.number)} · ${leaf.part.title[props.locale]}`
  }
  if (leaf.kind === 'contents') return t.value.contents
  return ''
}

/* ---- page-flip lifecycle ---- */

const source = ref<HTMLElement | null>(null)
const host = ref<HTMLElement | null>(null)
const closeButton = ref<HTMLButtonElement | null>(null)
const current = ref(0)
const ready = ref(false)
let book: any = null
let openTimer: ReturnType<typeof setTimeout> | undefined
let previousFocus: HTMLElement | null = null
let previousOverflow = ''

const total = computed(() => leaves.value.length)
const status = computed(() => {
  const leaf = leaves.value[current.value]
  if (!leaf) return ''
  if (leaf.kind === 'front' || leaf.kind === 'title' || current.value <= 2) {
    return t.value.titleLead + ' ' + t.value.titleAccent
  }
  if (leaf.kind === 'back' || current.value >= total.value - 2) return t.value.end
  const right = leaves.value[current.value + 1]
  const label = runningHead(leaf) || (right ? runningHead(right) : '')
  return label || t.value.contents
})

function onKey(event: KeyboardEvent) {
  if (!book) return
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
  } else if (event.key === 'ArrowRight' || event.key === 'PageDown') {
    event.preventDefault()
    book.flipNext()
  } else if (event.key === 'ArrowLeft' || event.key === 'PageUp') {
    event.preventDefault()
    book.flipPrev()
  }
}

/* Contents lines are buttons that turn to the part; chapter lines are ordinary links,
   so VitePress's router opens them and the landing page (and this book) unmounts. */
function onHostClick(event: MouseEvent) {
  const target = (event.target as Element | null)?.closest<HTMLElement>('[data-goto]')
  if (!target || !book) return
  event.preventDefault()
  // A long jump is a thumb through the block, not forty separate turns.
  book.turnToPage(Number(target.dataset.goto))
  current.value = book.getCurrentPageIndex()
}

onMounted(async () => {
  previousFocus = document.activeElement as HTMLElement | null
  previousOverflow = document.documentElement.style.overflow
  document.documentElement.style.overflow = 'hidden'
  window.addEventListener('keydown', onKey)
  await nextTick()
  closeButton.value?.focus()

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const { PageFlip } = await import('page-flip')
  if (!host.value || !source.value) return

  // page-flip takes ownership of the leaf elements and moves them around the DOM, so
  // it gets clones; Vue keeps the originals in a hidden source and never sees a
  // node it rendered disappear.
  for (const leaf of source.value.children) host.value.appendChild(leaf.cloneNode(true))

  book = new PageFlip(host.value, {
    width: 400,
    height: 556,
    size: 'stretch',
    minWidth: 260,
    maxWidth: 520,
    minHeight: 360,
    maxHeight: 722,
    showCover: true,
    usePortrait: true,
    autoSize: true,
    drawShadow: true,
    maxShadowOpacity: 0.45,
    flippingTime: reduced ? 160 : 900,
    mobileScrollSupport: false,
    showPageCorners: !reduced,
    clickEventForward: true,
    // Clicks belong to the links and contents lines on the page; turning is done
    // by dragging a corner, swiping, the arrow keys, or the buttons below.
    disableFlipByClick: true,
  })
  book.loadFromHTML(host.value.querySelectorAll('.leaf'))
  book.on('flip', (e: { data: number }) => {
    current.value = e.data
  })
  ready.value = true

  // The book arrives closed and the front board turns on its own, so the first thing
  // a reader sees is the motion they will use for every other page.
  openTimer = setTimeout(() => book?.flipNext(), reduced ? 0 : 420)
})

onBeforeUnmount(() => {
  clearTimeout(openTimer)
  window.removeEventListener('keydown', onKey)
  document.documentElement.style.overflow = previousOverflow
  try {
    book?.destroy()
  } catch {
    /* the library may already have detached its block */
  }
  book = null
  previousFocus?.focus?.()
})
</script>

<template>
  <Teleport to="body">
    <div
      class="reader"
      :class="{ 'is-ready': ready }"
      role="dialog"
      aria-modal="true"
      :aria-label="t.dialog"
      :lang="locale"
      @click.self="emit('close')"
    >
      <button ref="closeButton" type="button" class="reader-close" :aria-label="t.close" @click="emit('close')">
        <span aria-hidden="true">×</span>
      </button>

      <div class="reader-stage">
        <!-- page-flip writes inline sizing onto its host, so the size cap lives on a
             wrapper it never touches. -->
        <div class="reader-book">
          <div ref="host" @click="onHostClick" />
        </div>
      </div>

      <div class="reader-bar">
        <button type="button" :aria-label="t.prev" :disabled="current === 0" @click="book?.flipPrev()">←</button>
        <p class="reader-status" aria-live="polite">{{ status }}</p>
        <button type="button" :aria-label="t.next" :disabled="current >= total - 1" @click="book?.flipNext()">→</button>
      </div>
      <p class="reader-hint">{{ t.hint }}</p>

      <!-- Print source for page-flip; cloned into the book above, never shown. -->
      <div ref="source" class="reader-source" aria-hidden="true">
        <div
          v-for="(leaf, i) in leaves"
          :key="i"
          class="leaf"
          :class="[`leaf-${leaf.kind}`, i % 2 === 1 ? 'leaf-verso' : 'leaf-recto']"
          :data-density="isHard(leaf) ? 'hard' : 'soft'"
        >
          <div class="leaf-inner">
            <template v-if="leaf.kind === 'front'">
              <span class="front-frame" />
              <span class="front-kicker">{{ t.kicker }}</span>
              <span class="front-title">
                <span>{{ t.titleLead }}</span>
                <strong>{{ t.titleAccent }}</strong>
              </span>
              <span class="front-rule" />
              <span class="front-byline">{{ t.byline }}</span>
            </template>

            <template v-else-if="leaf.kind === 'back'">
              <span class="front-frame" />
            </template>

            <template v-else-if="leaf.kind === 'title'">
              <span class="title-kicker">{{ t.kicker }}</span>
              <span class="title-main">
                <span>{{ t.titleLead }}</span>
                <em>{{ t.titleAccent }}</em>
              </span>
              <span class="title-rule" />
              <span class="title-byline">{{ t.byline }}</span>
              <span class="title-edition">{{ t.edition(parts.length, chapterTotal) }}</span>
            </template>

            <template v-else-if="leaf.kind === 'contents'">
              <span class="head">{{ t.contents }}</span>
              <h3 v-if="i % 2 === 1" class="contents-title">{{ t.contents }}</h3>
              <ol class="contents">
                <li v-for="item in leaf.items" :key="item.number">
                  <button type="button" :data-goto="item.leaf">
                    <span class="num">{{ item.number }}</span>
                    <span class="ttl">{{ item.title }}</span>
                    <span class="dots" />
                    <span class="pg">{{ item.leaf }}</span>
                  </button>
                </li>
              </ol>
              <span class="folio">{{ i }}</span>
            </template>

            <template v-else-if="leaf.kind === 'opener'">
              <span class="opener-number">{{ leaf.part.number }}</span>
              <span class="opener-label">{{ t.part(leaf.part.number) }}</span>
              <h3 class="opener-title">{{ leaf.part.title[locale] }}</h3>
              <span class="title-rule" />
              <span class="opener-count">{{ t.chapters(leaf.part.chapters.length) }}</span>
            </template>

            <template v-else-if="leaf.kind === 'list'">
              <span class="head">{{ runningHead(leaf) }}<template v-if="leaf.continued"> ({{ t.continued }})</template></span>
              <ol class="chapters">
                <li v-for="entry in leaf.entries" :key="entry.href">
                  <a :href="entry.href">
                    <span class="num">{{ entry.number }}</span>
                    <span class="ttl">{{ entry.title }}</span>
                    <span class="go">→</span>
                  </a>
                </li>
              </ol>
              <span class="folio">{{ i }}</span>
            </template>

            <template v-else-if="leaf.kind === 'notes'">
              <span class="head">{{ t.notes }}</span>
              <span class="ruled" />
              <span class="folio">{{ i }}</span>
            </template>

            <template v-else-if="leaf.kind === 'endpaper'">
              <span class="endpaper-mark" />
            </template>
          </div>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.reader {
  --paper: #f1e9d6;
  --paper-ink: #3b3026;
  --paper-muted: #7a6650;
  --paper-rule: rgb(122 92 58 / 22%);
  --accent: #9d6e4a;
  --cover: #452c25;
  --cover-deep: #2a1a15;
  --grain-paper: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.6' numOctaves='3' seed='11' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 .35 0 0 0 0 .27 0 0 0 0 .18 .9 0 0 0 -.52'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  --grain-cloth: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1.6 0 0 0 -.8'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");

  position: fixed;
  inset: 0;
  z-index: 200;
  display: grid;
  grid-template-rows: 1fr auto auto;
  place-items: center;
  padding: clamp(16px, 4vh, 48px) 16px 18px;
  background:
    radial-gradient(ellipse at 50% 45%, rgb(40 28 20 / 72%), rgb(10 7 5 / 94%) 75%);
  backdrop-filter: blur(6px);
  opacity: 0;
  animation: reader-in 260ms ease forwards;
}

@keyframes reader-in {
  to {
    opacity: 1;
  }
}

.reader-stage {
  display: grid;
  place-items: center;
  width: 100%;
  height: 100%;
  min-height: 0;
}

.reader-book {
  /* Two pages side by side at 400:556, sized so the spread and the controls under it
     always fit the viewport height. */
  width: min(1040px, 94vw, (100dvh - 170px) * 1.44);
  filter: drop-shadow(0 24px 34px rgb(0 0 0 / 45%));
}

.reader-close {
  position: absolute;
  top: 14px;
  right: 18px;
  z-index: 2;
  width: 40px;
  height: 40px;
  border-radius: 50%;
  color: #efe2c8;
  font-size: 1.6rem;
  line-height: 1;
  background: rgb(255 255 255 / 6%);
  border: 1px solid rgb(255 240 215 / 18%);
  cursor: pointer;
}

.reader-close:hover,
.reader-bar button:hover:not(:disabled) {
  background: rgb(255 255 255 / 12%);
}

.reader-bar {
  display: flex;
  gap: 16px;
  align-items: center;
  margin-top: 14px;
  color: #e9dcc2;
  font-family: var(--sdp-font-ui);
}

.reader-bar button {
  width: 38px;
  height: 38px;
  border-radius: 50%;
  color: inherit;
  font-size: 1rem;
  background: rgb(255 255 255 / 6%);
  border: 1px solid rgb(255 240 215 / 18%);
  cursor: pointer;
}

.reader-bar button:disabled {
  opacity: 0.3;
  cursor: default;
}

.reader-status {
  min-width: 16ch;
  margin: 0;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-align: center;
  text-transform: uppercase;
}

.reader-hint {
  margin: 6px 0 0;
  color: rgb(233 220 194 / 55%);
  font-family: var(--sdp-font-ui);
  font-size: 0.72rem;
}

.reader-close:focus-visible,
.reader-bar button:focus-visible {
  outline: 2px solid #e4ad7b;
  outline-offset: 2px;
}

.reader-source {
  display: none;
}

/* ---- leaves (cloned out of Vue's tree, so these rules must not rely on scoping) ---- */

.reader :deep(.leaf) {
  overflow: hidden;
  color: var(--paper-ink);
  background:
    var(--grain-paper),
    var(--paper);
  font-family: var(--sdp-font-reading);
}

/* The gutter: paper curves into the binding, so each leaf darkens toward it. */
.reader :deep(.leaf-verso) {
  background:
    linear-gradient(270deg, rgb(80 58 34 / 26%), rgb(80 58 34 / 8%) 5%, transparent 13%),
    var(--grain-paper),
    var(--paper);
}

.reader :deep(.leaf-recto) {
  background:
    linear-gradient(90deg, rgb(80 58 34 / 26%), rgb(80 58 34 / 8%) 5%, transparent 13%),
    var(--grain-paper),
    var(--paper);
}

.reader :deep(.leaf-inner) {
  position: relative;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  height: 100%;
  padding: 11% 11% 13%;
}

.reader :deep(.leaf-front),
.reader :deep(.leaf-back) {
  color: #f0e5ce;
  background:
    var(--grain-cloth),
    repeating-linear-gradient(0deg, rgb(255 255 255 / 3.5%) 0 1px, transparent 1px 2.5px),
    repeating-linear-gradient(90deg, rgb(0 0 0 / 9%) 0 1px, transparent 1px 2.5px),
    linear-gradient(90deg, rgb(0 0 0 / 34%), rgb(255 255 255 / 6%) 2.4%, rgb(0 0 0 / 20%) 5%, transparent 10%),
    var(--cover);
}

.reader :deep(.leaf-back) {
  background:
    var(--grain-cloth),
    repeating-linear-gradient(0deg, rgb(255 255 255 / 3.5%) 0 1px, transparent 1px 2.5px),
    repeating-linear-gradient(90deg, rgb(0 0 0 / 9%) 0 1px, transparent 1px 2.5px),
    linear-gradient(270deg, rgb(0 0 0 / 34%), transparent 10%),
    var(--cover-deep);
}

.reader :deep(.leaf-front .leaf-inner) {
  justify-content: center;
  gap: 22px;
  padding-left: 15%;
}

.reader :deep(.front-frame) {
  position: absolute;
  inset: 14px 14px 14px 24px;
  box-shadow:
    inset 1px 1px 0 rgb(0 0 0 / 38%),
    inset -1px -1px 0 rgb(255 235 205 / 7%),
    1px 1px 0 rgb(255 235 205 / 7%);
}

.reader :deep(.front-kicker),
.reader :deep(.front-byline) {
  font-family: var(--sdp-font-ui);
  font-size: 0.68rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}

.reader :deep(.front-title) {
  display: flex;
  flex-direction: column;
  font-family: var(--sdp-font-display);
  font-size: clamp(2rem, 4.4vw, 3rem);
  line-height: 0.95;
  letter-spacing: -0.04em;
}

.reader :deep(.front-title strong) {
  color: #dca472;
  font-weight: inherit;
  font-style: italic;
}

.reader :deep(.front-rule),
.reader :deep(.title-rule) {
  width: 40px;
  height: 1px;
  background: #c99462;
}

.reader :deep(.leaf-endpaper) {
  background:
    radial-gradient(circle at 50% 50%, rgb(110 80 45 / 20%) 0 1px, transparent 1.5px) 0 0 / 9px 9px,
    var(--grain-paper),
    #cdb891;
}

.reader :deep(.endpaper-mark) {
  position: absolute;
  inset: 12%;
  border: 1px solid rgb(117 88 54 / 18%);
}

/* Title page. */
.reader :deep(.leaf-title .leaf-inner) {
  align-items: center;
  justify-content: center;
  gap: 18px;
  text-align: center;
}

.reader :deep(.title-kicker),
.reader :deep(.title-edition),
.reader :deep(.opener-label),
.reader :deep(.opener-count),
.reader :deep(.head) {
  color: var(--paper-muted);
  font-family: var(--sdp-font-ui);
  font-size: 0.62rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}

.reader :deep(.title-main) {
  display: flex;
  flex-direction: column;
  font-family: var(--sdp-font-display);
  font-size: clamp(1.9rem, 3.8vw, 2.7rem);
  font-weight: 540;
  line-height: 1;
  letter-spacing: -0.035em;
}

.reader :deep(.title-main em) {
  color: var(--accent);
}

.reader :deep(.title-byline) {
  font-size: 0.92rem;
  font-style: italic;
}

.reader :deep(.title-edition) {
  margin-top: auto;
}

/* Running head and folio. */
.reader :deep(.head) {
  padding-bottom: 8px;
  margin-bottom: 18px;
  border-bottom: 1px solid var(--paper-rule);
}

.reader :deep(.leaf-recto .head) {
  text-align: right;
}

.reader :deep(.folio) {
  position: absolute;
  bottom: 5.5%;
  color: var(--paper-muted);
  font-family: var(--sdp-font-ui);
  font-size: 0.66rem;
  font-variant-numeric: oldstyle-nums;
}

.reader :deep(.leaf-verso .folio) {
  left: 11%;
}

.reader :deep(.leaf-recto .folio) {
  right: 11%;
}

/* Contents. */
.reader :deep(.contents-title) {
  margin: 0 0 14px;
  font-family: var(--sdp-font-display);
  font-size: 1.6rem;
  font-weight: 540;
}

.reader :deep(.contents),
.reader :deep(.chapters) {
  margin: 0;
  padding: 0;
  list-style: none;
}

.reader :deep(.contents button),
.reader :deep(.chapters a) {
  display: flex;
  gap: 10px;
  align-items: baseline;
  width: 100%;
  padding: 0.32em 0;
  color: inherit;
  font: inherit;
  font-size: clamp(0.78rem, 1.3vw, 0.92rem);
  line-height: 1.3;
  text-align: left;
  text-decoration: none;
  background: none;
  border: 0;
  cursor: pointer;
}

.reader :deep(.num) {
  min-width: 2.4em;
  color: var(--accent);
  font-family: var(--sdp-font-ui);
  font-size: 0.82em;
  font-weight: 650;
  font-variant-numeric: tabular-nums;
}

.reader :deep(.dots) {
  flex: 1;
  min-width: 12px;
  border-bottom: 1px dotted var(--paper-rule);
  transform: translateY(-4px);
}

.reader :deep(.pg) {
  color: var(--paper-muted);
  font-size: 0.85em;
  font-variant-numeric: oldstyle-nums;
}

.reader :deep(.chapters li) {
  border-bottom: 1px solid rgb(122 92 58 / 12%);
}

.reader :deep(.chapters a) {
  padding: 0.55em 0;
}

.reader :deep(.chapters .ttl) {
  flex: 1;
}

.reader :deep(.go) {
  color: var(--accent);
  opacity: 0;
  transition: opacity 160ms ease, transform 160ms ease;
}

.reader :deep(.chapters a:hover .go),
.reader :deep(.chapters a:focus-visible .go) {
  opacity: 1;
  transform: translateX(3px);
}

.reader :deep(.chapters a:hover .ttl),
.reader :deep(.contents button:hover .ttl) {
  color: var(--accent);
}

/* Part opener: a big numeral, sunk into the page the way letterpress figures are. */
.reader :deep(.leaf-opener .leaf-inner) {
  justify-content: center;
  gap: 14px;
}

.reader :deep(.opener-number) {
  color: rgb(157 110 74 / 26%);
  font-family: var(--sdp-font-display);
  font-size: clamp(4.5rem, 10vw, 7rem);
  font-weight: 500;
  line-height: 0.9;
  text-shadow: 0 1px 0 rgb(255 255 255 / 50%);
}

.reader :deep(.opener-title) {
  margin: 0;
  font-family: var(--sdp-font-display);
  font-size: clamp(1.6rem, 3vw, 2.2rem);
  font-weight: 540;
  line-height: 1.08;
  letter-spacing: -0.02em;
}

/* Notes: a ruled page, the habit of every fieldbook. */
.reader :deep(.ruled) {
  flex: 1;
  background: repeating-linear-gradient(180deg, transparent 0 25px, var(--paper-rule) 25px 26px);
}

.reader :deep(:lang(ja) .front-title strong),
.reader:lang(ja) :deep(.front-title strong) {
  font-style: normal;
}
</style>
