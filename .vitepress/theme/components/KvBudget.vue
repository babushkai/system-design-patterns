<script setup lang="ts">
import { computed, reactive } from 'vue'
import { useData } from 'vitepress'
import LlmExample from './LlmExample.vue'
import { kvBudget, poolMiB, positions } from './kvBudget.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const defaults = { requests: 8, pageSize: 16, prefix: 2048, reserve: 251 }
const inputs = reactive({ ...defaults })
const result = computed(() => kvBudget(inputs))
const adjustable = computed(() => [
  { key: 'requests', label: t('Requests', '要求数'), min: 1, max: 24 },
  { key: 'prefix', label: t('Common positions', '共通の位置数'), min: 0, max: positions },
  { key: 'reserve', label: t('Extra positions each', '各要求の追加予約'), min: 0, max: 2048 },
] as const)
const segments = computed(() => [
  { key: 'shared', label: t('Shared', '共有'), value: result.value.sharedMiB },
  { key: 'private', label: t('Private', '専用'), value: result.value.privateMiB },
  { key: 'growth', label: t('Growth', '追加枠'), value: result.value.growthMiB },
])
const format = (n: number) => n.toLocaleString('en-US')
const width = (n: number) => 100 * n / Math.max(poolMiB, result.value.totalMiB) + '%'
</script>

<template>
  <LlmExample :title="t('How many requests fit?', '何件の要求が入るか')" @reset="Object.assign(inputs, defaults)">
    <div>{{ t('4 GiB pool · 4,101 positions per request · 128 KiB each',
              '4 GiBの領域 · 1要求4,101位置 · 1位置128 KiB') }}</div>
    <div class="presets" role="group" :aria-label="t('Try a shared prefix', '共通の先頭部分を試す')">
      <span>{{ t('Try the exercise with', '設問の条件を試す') }}</span>
      <button v-for="prefix in [303, 304]" :key="prefix" type="button"
              @click="Object.assign(inputs, defaults, { prefix })">
        {{ prefix }}{{ t(' common positions', '位置を共有') }}
      </button>
    </div>
    <div class="controls">
      <label v-for="field in adjustable" :key="field.key">
        <span class="row">{{ field.label }} <b>{{ format(inputs[field.key]) }}</b></span>
        <input v-model.number="inputs[field.key]" type="range" :min="field.min" :max="field.max"
               :aria-label="field.label" />
      </label>
      <label>
        <span class="row">{{ t('Positions per page', 'ページあたりの位置数') }}</span>
        <select v-model.number="inputs.pageSize" :aria-label="t('Positions per page', 'ページあたりの位置数')">
          <option v-for="size in [8, 16, 32, 64]" :key="size" :value="size">{{ size }}</option>
        </select>
      </label>
    </div>
    <div class="readout" :class="{ over: result.totalMiB > poolMiB }" role="status">
      <span class="row"><b>{{ format(result.totalMiB) }} MiB</b>
        {{ result.totalMiB > poolMiB
          ? t('Over by ', '超過 ') + format(result.totalMiB - poolMiB) + ' MiB'
          : t('Free ', '残り ') + format(poolMiB - result.totalMiB) + ' MiB' }}
      </span>
      <div class="meter" aria-hidden="true">
        <i v-for="s in segments" :key="s.key" :class="s.key" :style="{ width: width(s.value) }" />
        <i class="limit" :style="{ left: width(poolMiB) }" />
      </div>
      <div class="row legend">
        <div v-for="s in segments" :key="s.key">
          <i :class="s.key" />{{ s.label }} {{ format(s.value) }} MiB
        </div>
      </div>
      <span class="row">
        {{ t('Without sharing', '共有なし') }} {{ format(result.unsharedMiB) }} MiB
        <b>{{ t('Capacity', '収容上限') }} {{ format(result.maxRequests) }} {{ t('requests', '件') }}</b>
      </span>
    </div>
  </LlmExample>
</template>

<style scoped>
.limit { position: absolute; width: 2px; top: -4px; bottom: -4px; background: var(--vp-c-text-1); }
.shared { background: var(--vp-c-brand-1); }
.private { background: var(--vp-c-brand-3); }
.growth { background: repeating-linear-gradient(45deg, var(--vp-c-text-2) 0 2px, transparent 2px 4px); }
.over span:first-child { color: var(--vp-c-brand-1); font-weight: bold; }
</style>
