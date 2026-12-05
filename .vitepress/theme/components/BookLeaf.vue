<script setup lang="ts">
import { computed } from 'vue'
import bookManifest from '../../../book.manifest.json'

/*
 * A leaf that appears both in the 3D volume and in the page-turning layer that takes
 * over from it. Rendering it from one component is what makes the hand-off invisible:
 * the same markup, the same type, the same paper, at the same size. Spans only, since
 * the 3D copy lives inside the cover link.
 */

type Locale = 'en' | 'ja'
const props = defineProps<{ kind: 'title' | 'endpaper'; locale: Locale }>()

const parts = (bookManifest as unknown as { parts: { chapters: unknown[] }[] }).parts
const chapterTotal = parts.reduce((sum, p) => sum + p.chapters.length, 0)

const copy = {
  en: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'System Design',
    titleAccent: 'Patterns',
    byline: 'Distributed systems · Data · ML · AI',
    edition: `${parts.length} parts · ${chapterTotal} chapters`,
    turn: 'Turn the page',
  },
  ja: {
    kicker: 'Architecture Fieldbook',
    titleLead: 'システム設計',
    titleAccent: 'パターン',
    byline: '分散システム · データ · ML · AI',
    edition: `全${parts.length}部 · ${chapterTotal}章`,
    turn: 'ページをめくる',
  },
}
const t = computed(() => copy[props.locale])
</script>

<template>
  <span v-if="kind === 'title'" class="book-leaf book-leaf-title" :lang="locale">
    <span class="kicker">{{ t.kicker }}</span>
    <span class="title">
      <span>{{ t.titleLead }}</span>
      <em>{{ t.titleAccent }}</em>
    </span>
    <span class="rule" />
    <span class="byline">{{ t.byline }}</span>
    <span class="edition">{{ t.edition }}</span>
    <span class="turn">{{ t.turn }} →</span>
  </span>
  <span v-else class="book-leaf book-leaf-endpaper">
    <span class="mark" />
  </span>
</template>

<style scoped>
.book-leaf {
  --grain-paper: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.6' numOctaves='3' seed='11' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 .35 0 0 0 0 .27 0 0 0 0 .18 .9 0 0 0 -.52'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
  overflow: hidden;
}

/* Title page: a recto, so the gutter shade is on its left. */
.book-leaf-title {
  align-items: center;
  justify-content: center;
  gap: 14px;
  padding: 12% 10% 14% 13%;
  color: #3b3026;
  font-family: var(--sdp-font-reading);
  text-align: center;
  background:
    linear-gradient(90deg, rgb(80 58 34 / 24%), rgb(80 58 34 / 7%) 5%, transparent 13%),
    var(--grain-paper),
    #efe7d4;
}

.kicker,
.edition,
.turn {
  color: #7a6650;
  font-family: var(--sdp-font-ui);
  font-size: 0.56rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  line-height: 1.4;
  text-transform: uppercase;
}

.title {
  display: flex;
  flex-direction: column;
  font-family: var(--sdp-font-display);
  font-size: 1.9rem;
  font-weight: 540;
  line-height: 1;
  letter-spacing: -0.035em;
}

.title em {
  color: #9d6e4a;
}

.book-leaf-title:lang(ja) .title em {
  font-style: normal;
}

.rule {
  width: 32px;
  height: 1px;
  background: #9d6e4a;
}

.byline {
  font-size: 0.8rem;
  font-style: italic;
  line-height: 1.4;
}

.edition {
  margin-top: 18px;
}

.turn {
  position: absolute;
  right: 10%;
  bottom: 6%;
  color: #9d6e4a;
}

/* Endpaper: pasted down on the inside of the front board, so it sits on the left of
   the first spread and its gutter shade is on the right. */
.book-leaf-endpaper {
  background:
    linear-gradient(270deg, rgb(70 50 31 / 26%), transparent 12%),
    var(--grain-paper),
    radial-gradient(circle at 50% 50%, rgb(110 80 45 / 18%) 0 1px, transparent 1.5px) 0 0 / 9px 9px,
    #c9b48e;
}

.mark {
  position: absolute;
  inset: 12%;
  border: 1px solid rgb(117 88 54 / 18%);
}
</style>
