<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { countPage, privacyState, setAnalytics } from '../readership.mjs'

const { page, lang } = useData()
const ja = computed(() => lang.value === 'ja')
const state = ref('blocked')

function refresh() {
  state.value = privacyState()
}

function change(event: Event) {
  state.value = setAnalytics((event.target as HTMLInputElement).checked)
}

onMounted(() => {
  refresh()
  window.addEventListener('storage', refresh)
  if (import.meta.env.PROD) {
    // Only a completed navigation changes the published file. Search, anchors
    // and interactions inside the chapter do not generate extra page views.
    watch(() => page.value.relativePath, () => countPage(page.value), { immediate: true, flush: 'post' })
  }
})

onUnmounted(() => window.removeEventListener('storage', refresh))
</script>

<template>
  <details class="reader-privacy">
    <summary>{{ ja ? 'プライバシーとアクセス解析' : 'Privacy and analytics' }}</summary>
    <p>
      <a href="https://vercel.com/docs/analytics/privacy-policy" target="_blank" rel="noreferrer">Vercel Web Analytics</a>
      <template v-if="ja">でページごとの閲覧数や訪問者数、参照元サイト、国、ブラウザ、端末の種類を集計します。解析用の Cookie は使いません。訪問者の集計に使うハッシュは24時間で破棄されます。検索語や URL のクエリ、ページ内の移動は記録しません。</template>
      <template v-else> counts visitors and page views by chapter, referring site, country, browser and device. It uses a visitor hash that expires after 24 hours, without analytics cookies. We exclude search terms, URL parameters and jumps within a page.</template>
    </p>
    <p v-if="state === 'blocked'">{{ ja ? 'このページではアクセス解析は無効です。' : 'Analytics is off for this visit.' }}</p>
    <label v-else>
      <input type="checkbox" :checked="state === 'on'" @change="change" />
      {{ ja ? 'このブラウザでの閲覧を集計に含める' : 'Include page views from this browser' }}
    </label>
  </details>
</template>

<style scoped>
.reader-privacy {
  color: var(--vp-c-text-2);
  font: 0.82rem/1.6 var(--sdp-font-ui);
  margin-bottom: 1rem;
}
.VPPage .reader-privacy {
  max-width: 40rem;
  margin: 0 auto;
  padding: 1rem 1.5rem;
}
summary { cursor: pointer; width: fit-content; }
summary:hover, a { color: var(--sdp-accent); }
a { text-decoration: underline; }
p { margin: 0.5rem 0; }
label { display: inline-flex; align-items: center; gap: 0.5rem; cursor: pointer; }
input { appearance: auto; accent-color: var(--sdp-accent); }
@media print { .reader-privacy { display: none; } }
</style>
