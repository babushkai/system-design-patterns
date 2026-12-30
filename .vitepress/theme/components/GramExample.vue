<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import LlmExample from './LlmExample.vue'
import { gramExample } from './llmExamples.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const b = ref(2)
const result = computed(() => gramExample(b.value))
const products = computed(() => [
  { title: t('Token Gram', 'トークンのグラム行列'), rows: result.value.tokens },
  { title: t('Feature Gram', '特徴のグラム行列'), rows: result.value.features },
])
</script>

<template>
  <LlmExample :title="t('When does a direction disappear?', '方向が一つ消えるのはいつか')" @reset="b = 2">
    <div>{{ t('Use the three states', '三つの状態') }} (1, 0), (0, b), (1, b).</div>
    <div class="controls">
      <label>
        <span class="row">{{ t('Second feature', '第2の特徴') }} <b>b = {{ b.toFixed(1) }}</b></span>
        <input v-model.number="b" type="range" min="0" max="4" step="0.1"
               :aria-label="t('Second feature b', '第2の特徴 b')" />
      </label>
    </div>
    <div class="products">
      <div v-for="product in products" :key="product.title">
        <b>{{ product.title }}</b>
        <table :aria-label="product.title">
          <tbody>
            <tr v-for="(row, i) in product.rows" :key="i">
              <td v-for="(value, j) in row" :key="j" :class="{ diagonal: i === j }">
                {{ Number(value.toFixed(2)) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="readout" role="status">
      <div class="row">
        <span>{{ t('Rank', 'ランク') }} <b>{{ result.rank }}</b></span>
        <span>{{ t('Stable rank', '安定ランク') }} <b>{{ result.stableRank.toFixed(3) }}</b></span>
      </div>
      <div class="row">
        <span>{{ t('Feature eigenvalues', '特徴側の固有値') }}</span>
        <b>{{ result.major.toFixed(3) }}, {{ result.minor.toFixed(3) }}</b>
      </div>
      <div class="meter" aria-hidden="true">
        <i :style="{ width: 100 * (1 - result.discardedFraction) + '%' }" />
      </div>
      {{ t('Squared norm lost in a rank-one approximation of X', 'Xのランク1近似で失う二乗ノルムの割合') }}
      <b>{{ (100 * result.discardedFraction).toFixed(2) }}%</b>
    </div>
  </LlmExample>
</template>

<style scoped>
.products { display: flex; flex-wrap: wrap; justify-content: space-evenly; gap: 1rem; text-align: center; margin-bottom: 1rem; }
.products table { display: table; margin: 0.45rem auto 0; font-size: 0.85rem; }
.products td { padding: 0.25rem 0.35rem; min-width: 3.2rem; color: var(--vp-c-text-1); text-align: center; }
.products .diagonal, .meter { background: var(--vp-c-brand-soft); }
.diagonal { font-weight: bold; }
.meter i { background: var(--vp-c-brand-1); }
</style>
