<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import LlmExample from './LlmExample.vue'
import { groupExample, groupSizes } from './llmExamples.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const percent = ref(50)
const size = ref(4)
const reset = () => {
  percent.value = 50
  size.value = 4
}
const group = computed(() => groupExample(percent.value / 100, size.value))
const outcomes = computed(() => [
  { key: 'fail', label: t('All wrong', '全て不正解'), p: group.value.failures },
  { key: 'mixed', label: t('Mixed', '混在'), p: group.value.mixed },
  { key: 'pass', label: t('All correct', '全て正解'), p: group.value.successes },
])
</script>

<template>
  <LlmExample :title="t('Which groups give a learning signal?', 'どの組から学習信号が得られるか')" @reset="reset">
    {{ t('1,024 independent completions · one prompt per group · binary rewards',
         '独立な生成1,024件 · 1グループ1問 · 二値報酬') }}
    <div class="controls">
      <label>
        <span class="row">{{ t('Success per attempt', '1回の成功確率') }} <b>{{ percent }}%</b></span>
        <input v-model.number="percent" type="range" min="0" max="100"
               :aria-label="t('Success probability in percent', '成功確率の百分率')" />
      </label>
      <label>
        {{ t('Attempts per prompt', '1問あたりの試行数') }}
        <select v-model.number="size" :aria-label="t('Attempts per prompt', '1問あたりの試行数')">
          <option v-for="value in groupSizes" :key="value" :value="value">{{ value }}</option>
        </select>
      </label>
    </div>
    <div class="readout" role="status">
      <div class="row">
        <span>{{ t('Prompts', '問題数') }} <b>{{ group.prompts }}</b></span>
        <span>{{ t('Expected mixed groups', '混在する組の期待数') }} <b>{{ group.informative.toFixed(2) }}</b></span>
      </div>
      <div class="meter" aria-hidden="true">
        <i v-for="item in outcomes" :key="item.key" :class="item.key" :style="{ width: 100 * item.p + '%' }" />
      </div>
      <div class="row legend">
        <div v-for="item in outcomes" :key="item.key">
          <i :class="item.key" />{{ item.label }} {{ (100 * item.p).toFixed(2) }}%
        </div>
      </div>
      {{ t('Only mixed groups have nonzero centered outcome rewards. Actual token costs depend on response length.',
           '報酬から平均を引いて差が残るのは混在する組だけだ。実際のトークン費用は応答長で変わる。') }}
    </div>
  </LlmExample>
</template>

<style scoped>
.fail { background: repeating-linear-gradient(45deg, var(--vp-c-text-2) 0 2px, transparent 2px 4px); }
.mixed { background: var(--vp-c-brand-1); }
.pass { background: var(--vp-c-text-2); }
</style>
