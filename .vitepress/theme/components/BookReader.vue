<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import bookManifest from '../../../book.manifest.json'

/*
 * The leaves of the open volume, turned in place over the book itself. BookVolume
 * swings the cover open, measures the leaf, and mounts this component on top at that
 * size, so the reader never sees a second book. Where there is room the book lies
 * open as a spread, so a turned leaf comes to rest on the left the way paper does;
 * on a phone it is one leaf at a time.
 */

type Locale = 'en' | 'ja'
type LocalizedTitle = Record<Locale, string>
type BookChapter = { route: string; title: LocalizedTitle }
type BookPart = { number: number; dir: string; title: LocalizedTitle; chapters: BookChapter[] }

const props = defineProps<{ locale: Locale; width: number; height: number; spread: boolean }>()
const emit = defineEmits<{ close: [] }>()

const parts = (bookManifest as unknown as { parts: BookPart[] }).parts
const CHAPTERS_PER_LEAF = 8
const PARTS_PER_CONTENTS_LEAF = 11

const copy = {
  en: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'System Design',
    titleAccent: 'Patterns',
    byline: 'Distributed systems · Data · ML · AI',
    edition: (p: number, c: number) => `${p} parts · ${c} chapters`,
    turn: 'Turn the page',
    contents: 'Contents',
    part: (n: number) => `Part ${n}`,
    chapters: (n: number) => `${n} chapters`,
    continued: 'continued',
    notes: 'Notes',
    end: 'End of contents',
    endNote: 'Close the book, or turn back to the contents.',
    prev: 'Previous page',
    next: 'Next page',
    close: 'Close',
  },
  ja: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'システム設計',
    titleAccent: 'パターン',
    byline: '分散システム · データ · ML · AI',
    edition: (p: number, c: number) => `全${p}部 · ${c}章`,
    turn: 'ページをめくる',
    contents: '目次',
    part: (n: number) => `第${n}部`,
    chapters: (n: number) => `${n}章`,
    continued: '続き',
    notes: 'ノート',
    end: '目次の終わり',
    endNote: '本を閉じるか、目次に戻ってください。',
    prev: '前のページ',
    next: '次のページ',
    close: '閉じる',
  },
}
const t = computed(() => copy[props.locale])
const chapterTotal = parts.reduce((sum, p) => sum + p.chapters.length, 0)

type Entry = { number: string; title: string; href: string }
type Leaf =
  | { kind: 'endpaper' }
  | { kind: 'notes'; part: BookPart }
  | { kind: 'title' }
  | { kind: 'contents'; items: { number: number; title: string; leaf: number }[]; first: boolean }
  | { kind: 'opener'; part: BookPart }
  | { kind: 'list'; part: BookPart; entries: Entry[]; continued: boolean }
  | { kind: 'end' }

const leaves = computed<Leaf[]>(() => {
  // In a spread, leaf 0 is the pasted-down endpaper the cover brought with it, so the
  // title page sits on the right; part openers go on the left facing their lists.
  const spread = props.spread
  const out: Leaf[] = spread ? [{ kind: 'endpaper' }, { kind: 'title' }] : [{ kind: 'title' }]
  const contentsAt = out.length
  const contentsLeaves = Math.ceil(parts.length / PARTS_PER_CONTENTS_LEAF)
  for (let i = 0; i < contentsLeaves; i++) out.push({ kind: 'contents', items: [], first: i === 0 })
  const openerLeaf = new Map<number, number>()

  for (const part of parts) {
    if (spread && out.length % 2 === 1) out.push({ kind: 'notes', part: parts[Math.max(0, part.number - 2)] })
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
  }
  if (spread && out.length % 2 === 1) out.push({ kind: 'notes', part: parts[parts.length - 1] })
  out.push({ kind: 'end' })
  if (spread) out.push({ kind: 'endpaper' })

  const items = parts.map((p) => ({
    number: p.number,
    title: p.title[props.locale],
    leaf: openerLeaf.get(p.number) ?? 0,
  }))
  for (let i = 0; i < contentsLeaves; i++) {
    out[contentsAt + i] = {
      kind: 'contents',
      first: i === 0,
      items: items.slice(i * PARTS_PER_CONTENTS_LEAF, (i + 1) * PARTS_PER_CONTENTS_LEAF),
    }
  }
  return out
})

function runningHead(leaf: Leaf) {
  if (leaf.kind === 'list') return `${t.value.part(leaf.part.number)} · ${leaf.part.title[props.locale]}`
  if (leaf.kind === 'contents') return t.value.contents
  return ''
}

/* ---- page-flip lifecycle ---- */

const source = ref<HTMLElement | null>(null)
const host = ref<HTMLElement | null>(null)
const current = ref(0)
let book: any = null

const total = computed(() => leaves.value.length)
const status = computed(() => {
  const leaf = leaves.value[current.value]
  if (!leaf || leaf.kind === 'title' || current.value === 0) return `${t.value.titleLead} ${t.value.titleAccent}`
  if (leaf.kind === 'opener') return `${t.value.part(leaf.part.number)} · ${leaf.part.title[props.locale]}`
  if (leaf.kind === 'end' || leaf.kind === 'endpaper') return t.value.end
  if (leaf.kind === 'notes') return runningHead({ kind: 'list', part: leaf.part, entries: [], continued: false })
  // In a spread the status names what the right-hand page holds when the left is
  // only an opener's facing page or a notes page.
  return runningHead(leaf)
})

function next() {
  book?.flipNext('bottom')
}

function prev() {
  book?.flipPrev('bottom')
}

function onKey(event: KeyboardEvent) {
  if (!book || event.defaultPrevented) return
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
  } else if (event.key === 'ArrowRight') {
    event.preventDefault()
    next()
  } else if (event.key === 'ArrowLeft') {
    event.preventDefault()
    prev()
  }
}

/* Contents lines are buttons that turn to the part; chapter lines are ordinary links,
   so VitePress's router opens them and the landing page (and this book) unmounts. */
function onHostClick(event: MouseEvent) {
  const target = (event.target as Element | null)?.closest<HTMLElement>('[data-goto]')
  if (!target || !book) return
  event.preventDefault()
  // A long jump is a thumb through the block, not twenty separate turns.
  book.turnToPage(Number(target.dataset.goto))
  current.value = book.getCurrentPageIndex()
}

onMounted(async () => {
  window.addEventListener('keydown', onKey)
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const { PageFlip } = await import('page-flip')
  await nextTick()
  if (!host.value || !source.value) return

  // page-flip takes ownership of the leaf elements and moves them around the DOM, so
  // it gets clones; Vue keeps the originals in a hidden source.
  for (const leaf of source.value.children) host.value.appendChild(leaf.cloneNode(true))

  // Each leaf is the size of the leaf under the cover. The host is two leaves wide in
  // a spread (landscape) and one leaf wide otherwise (portrait).
  book = new PageFlip(host.value, {
    width: Math.round(props.width),
    height: Math.round(props.height),
    size: 'fixed',
    usePortrait: !props.spread,
    showCover: false,
    autoSize: false,
    drawShadow: true,
    maxShadowOpacity: 0.35,
    flippingTime: reduced ? 160 : 760,
    mobileScrollSupport: false,
    showPageCorners: !reduced,
    clickEventForward: true,
    // Clicks belong to the links and contents lines on the page; turning is done by
    // dragging a corner, swiping, the arrow keys, or the buttons below the book.
    disableFlipByClick: true,
  })
  book.loadFromHTML(host.value.querySelectorAll('.leaf'))
  book.on('flip', (e: { data: number }) => {
    current.value = e.data
  })
})

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKey)
  try {
    book?.destroy()
  } catch {
    /* the library may already have detached its block */
  }
  book = null
})
</script>

<template>
  <div class="pages" :lang="locale">
    <div class="pages-book" :class="{ 'is-spread': spread }" :style="{ width: `${spread ? width * 2 : width}px`, height: `${height}px` }">
      <!-- page-flip writes inline sizing onto its host; the box above holds the size. -->
      <div ref="host" @click="onHostClick" />
    </div>

    <div class="pages-bar">
      <button type="button" :aria-label="t.prev" :disabled="current === 0" @click="prev">←</button>
      <p class="pages-status" aria-live="polite">{{ status }}</p>
      <button type="button" :aria-label="t.next" :disabled="current >= total - 1" @click="next">→</button>
      <button type="button" class="pages-close" @click="emit('close')">{{ t.close }}</button>
    </div>

    <!-- Print source for page-flip; cloned into the book above, never shown. -->
    <div ref="source" class="pages-source" aria-hidden="true">
      <div
        v-for="(leaf, i) in leaves"
        :key="i"
        class="leaf"
        :class="[`leaf-${leaf.kind}`, spread && i % 2 === 0 ? 'leaf-verso' : 'leaf-recto']"
        data-density="soft"
      >
        <div class="leaf-inner">
          <template v-if="leaf.kind === 'title'">
            <span class="title-kicker">{{ t.kicker }}</span>
            <span class="title-main">
              <span>{{ t.titleLead }}</span>
              <em>{{ t.titleAccent }}</em>
            </span>
            <span class="title-rule" />
            <span class="title-byline">{{ t.byline }}</span>
            <span class="title-edition">{{ t.edition(parts.length, chapterTotal) }}</span>
            <span class="title-turn">{{ t.turn }} →</span>
          </template>

          <template v-else-if="leaf.kind === 'contents'">
            <span class="head">{{ t.contents }}</span>
            <h3 v-if="leaf.first" class="contents-title">{{ t.contents }}</h3>
            <ol class="contents">
              <li v-for="item in leaf.items" :key="item.number">
                <button type="button" :data-goto="item.leaf">
                  <span class="num">{{ item.number }}</span>
                  <span class="ttl">{{ item.title }}</span>
                  <span class="dots" />
                  <span class="pg">{{ item.leaf + 1 }}</span>
                </button>
              </li>
            </ol>
            <span class="folio">{{ i + 1 }}</span>
          </template>

          <template v-else-if="leaf.kind === 'opener'">
            <span class="opener-number">{{ leaf.part.number }}</span>
            <span class="opener-label">{{ t.part(leaf.part.number) }}</span>
            <h3 class="opener-title">{{ leaf.part.title[locale] }}</h3>
            <span class="title-rule" />
            <span class="opener-count">{{ t.chapters(leaf.part.chapters.length) }}</span>
            <span class="folio">{{ i + 1 }}</span>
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
            <span class="folio">{{ i + 1 }}</span>
          </template>

          <template v-else-if="leaf.kind === 'notes'">
            <span class="head">{{ t.notes }}</span>
            <span class="ruled" />
            <span class="folio">{{ i + 1 }}</span>
          </template>

          <template v-else-if="leaf.kind === 'endpaper'">
            <span class="endpaper-mark" />
          </template>

          <template v-else-if="leaf.kind === 'end'">
            <span class="title-rule" />
            <span class="end-title">{{ t.end }}</span>
            <span class="title-byline">{{ t.endNote }}</span>
          </template>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.pages {
  --paper: #efe7d4;
  --paper-ink: #3b3026;
  --paper-muted: #7a6650;
  --paper-rule: rgb(122 92 58 / 22%);
  --accent: #9d6e4a;
  --grain-paper: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.6' numOctaves='3' seed='11' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 .35 0 0 0 0 .27 0 0 0 0 .18 .9 0 0 0 -.52'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

.pages-book {
  position: relative;
}

.pages-source {
  display: none;
}

.pages-bar {
  position: absolute;
  top: calc(100% + 18px);
  left: 0;
  right: 0;
  display: flex;
  gap: 10px;
  align-items: center;
  color: var(--vp-c-text-1);
  font-family: var(--sdp-font-ui);
}

.pages-bar button {
  min-width: 32px;
  height: 32px;
  padding: 0 10px;
  border-radius: 16px;
  color: inherit;
  font-size: 0.85rem;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  cursor: pointer;
}

.pages-bar button:hover:not(:disabled) {
  border-color: var(--sdp-accent);
}

.pages-bar button:disabled {
  opacity: 0.35;
  cursor: default;
}

.pages-bar button:focus-visible {
  outline: 2px solid var(--sdp-accent);
  outline-offset: 2px;
}

.pages-close {
  margin-left: auto;
  font-size: 0.72rem !important;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

.pages-status {
  flex: 0 1 auto;
  min-width: 0;
  margin: 0;
  overflow: hidden;
  color: var(--vp-c-text-2);
  font-size: 0.68rem;
  font-weight: 650;
  letter-spacing: 0.08em;
  text-overflow: ellipsis;
  text-transform: uppercase;
  white-space: nowrap;
}

/* ---- leaves (cloned out of Vue's tree; scoped attributes survive the clone) ---- */

.pages :deep(.leaf) {
  overflow: hidden;
  color: var(--paper-ink);
  font-family: var(--sdp-font-reading);
  /* Paper curves into the binding, so each leaf darkens toward the gutter. */
  background:
    linear-gradient(90deg, rgb(80 58 34 / 24%), rgb(80 58 34 / 7%) 5%, transparent 13%),
    var(--grain-paper),
    var(--paper);
}

.pages :deep(.leaf-verso) {
  background:
    linear-gradient(270deg, rgb(80 58 34 / 24%), rgb(80 58 34 / 7%) 5%, transparent 13%),
    var(--grain-paper),
    var(--paper);
}

.pages :deep(.leaf-verso .leaf-inner) {
  padding: 12% 13% 14% 10%;
}

.pages :deep(.leaf-verso .folio) {
  right: auto;
  left: 10%;
}

.pages :deep(.leaf-verso .head) {
  text-align: left;
}

/* The endpaper matches the inside of the board in BookVolume, which it stands in for. */
.pages :deep(.leaf-endpaper) {
  background:
    linear-gradient(270deg, rgb(70 50 31 / 26%), transparent 12%),
    var(--grain-paper),
    radial-gradient(circle at 50% 50%, rgb(110 80 45 / 18%) 0 1px, transparent 1.5px) 0 0 / 9px 9px,
    #c9b48e;
}

.pages :deep(.endpaper-mark) {
  position: absolute;
  inset: 12%;
  border: 1px solid rgb(117 88 54 / 18%);
}

.pages :deep(.ruled) {
  flex: 1;
  background: repeating-linear-gradient(180deg, transparent 0 23px, var(--paper-rule) 23px 24px);
}

.pages :deep(.leaf-inner) {
  position: relative;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  height: 100%;
  padding: 12% 10% 14% 13%;
}

.pages :deep(.title-kicker),
.pages :deep(.title-edition),
.pages :deep(.title-turn),
.pages :deep(.opener-label),
.pages :deep(.opener-count),
.pages :deep(.head) {
  color: var(--paper-muted);
  font-family: var(--sdp-font-ui);
  font-size: 0.56rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}

.pages :deep(.leaf-title .leaf-inner),
.pages :deep(.leaf-end .leaf-inner) {
  align-items: center;
  justify-content: center;
  gap: 14px;
  text-align: center;
}

.pages :deep(.title-main) {
  display: flex;
  flex-direction: column;
  font-family: var(--sdp-font-display);
  font-size: 1.9rem;
  font-weight: 540;
  line-height: 1;
  letter-spacing: -0.035em;
}

.pages :deep(.title-main em) {
  color: var(--accent);
}

.pages :deep(.title-rule) {
  width: 32px;
  height: 1px;
  background: var(--accent);
}

.pages :deep(.title-byline) {
  font-size: 0.8rem;
  font-style: italic;
}

.pages :deep(.title-edition) {
  margin-top: 18px;
}

.pages :deep(.title-turn) {
  position: absolute;
  right: 10%;
  bottom: 6%;
  color: var(--accent);
}

.pages :deep(.end-title) {
  font-family: var(--sdp-font-display);
  font-size: 1.2rem;
}

.pages :deep(.head) {
  padding-bottom: 7px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--paper-rule);
  text-align: right;
}

.pages :deep(.folio) {
  position: absolute;
  right: 10%;
  bottom: 6%;
  color: var(--paper-muted);
  font-family: var(--sdp-font-ui);
  font-size: 0.6rem;
  font-variant-numeric: oldstyle-nums;
}

.pages :deep(.contents-title) {
  margin: 0 0 10px;
  font-family: var(--sdp-font-display);
  font-size: 1.3rem;
  font-weight: 540;
}

.pages :deep(.contents),
.pages :deep(.chapters) {
  margin: 0;
  padding: 0;
  list-style: none;
}

.pages :deep(.contents button),
.pages :deep(.chapters a) {
  display: flex;
  gap: 8px;
  align-items: baseline;
  width: 100%;
  padding: 0.26em 0;
  color: inherit;
  font: inherit;
  font-size: 0.76rem;
  line-height: 1.25;
  text-align: left;
  text-decoration: none;
  background: none;
  border: 0;
  cursor: pointer;
}

.pages :deep(.num) {
  min-width: 2.2em;
  color: var(--accent);
  font-family: var(--sdp-font-ui);
  font-size: 0.82em;
  font-weight: 650;
  font-variant-numeric: tabular-nums;
}

.pages :deep(.dots) {
  flex: 1;
  min-width: 10px;
  border-bottom: 1px dotted var(--paper-rule);
  transform: translateY(-3px);
}

.pages :deep(.pg) {
  color: var(--paper-muted);
  font-size: 0.85em;
  font-variant-numeric: oldstyle-nums;
}

.pages :deep(.chapters li) {
  border-bottom: 1px solid rgb(122 92 58 / 12%);
}

.pages :deep(.chapters a) {
  padding: 0.5em 0;
}

.pages :deep(.chapters .ttl) {
  flex: 1;
}

.pages :deep(.go) {
  color: var(--accent);
  opacity: 0;
  transition: opacity 160ms ease, transform 160ms ease;
}

.pages :deep(.chapters a:hover .go),
.pages :deep(.chapters a:focus-visible .go) {
  opacity: 1;
  transform: translateX(3px);
}

.pages :deep(.chapters a:hover .ttl),
.pages :deep(.contents button:hover .ttl) {
  color: var(--accent);
}

.pages :deep(.leaf-opener .leaf-inner) {
  justify-content: center;
  gap: 10px;
}

.pages :deep(.opener-number) {
  color: rgb(157 110 74 / 26%);
  font-family: var(--sdp-font-display);
  font-size: 4.6rem;
  font-weight: 500;
  line-height: 0.9;
  text-shadow: 0 1px 0 rgb(255 255 255 / 50%);
}

.pages :deep(.opener-title) {
  margin: 0;
  font-family: var(--sdp-font-display);
  font-size: 1.5rem;
  font-weight: 540;
  line-height: 1.1;
  letter-spacing: -0.02em;
}
</style>
