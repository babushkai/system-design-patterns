<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import LlmExample from './LlmExample.vue'
import { iterationBudget, prefillExample, promptLength } from './llmExamples.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const format = (n: number) => n.toLocaleString('en-US')
const match = ref(0)
const active = ref(64)
const reset = () => {
  match.value = 0
  active.value = 64
}
const plan = computed(() => prefillExample(match.value, active.value))
const peak = computed(() => Math.max(...plan.value.chunks.map(c => c.pairs), 1))
</script>

<template>
  <LlmExample :title="t('What fits beside decode?', 'デコードと一緒に処理できる量')" @reset="reset">
    {{ t('2,048 prompt tokens · 512 positions per iteration · 16 per page',
         '入力2,048トークン · 1反復512位置 · 1ページ16位置') }}
    <div class="presets" role="group" :aria-label="t('Try two scheduling choices', '二つの処理計画を試す')">
      <span>{{ t('Reuse 1,536 positions with', '1,536位置を再利用する') }}</span>
      <button v-for="count in [64, 0]" :key="count" type="button"
              @click="match = 1536; active = count">
        {{ count ? t('64 replies in progress', '64件を生成中') : t('an idle worker', '空きワーカー') }}
      </button>
    </div>
    <div class="controls">
      <label>
        <span class="row">{{ t('Matching prefix', '一致する先頭') }} <b>{{ format(match) }}</b></span>
        <input v-model.number="match" type="range" min="0" :max="promptLength" step="1"
               :aria-label="t('Matching prefix length', '一致する先頭の長さ')" />
      </label>
      <label>
        <span class="row">{{ t('Active decodes', '生成中の系列') }} <b>{{ active }}</b></span>
        <input v-model.number="active" type="range" min="0" :max="iterationBudget" step="32"
               :aria-label="t('Active decodes', '生成中の系列数')" />
      </label>
    </div>
    <div class="readout" role="status">
      <div class="row">
        <span>{{ t('Reused positions', '再利用位置数') }} <b>{{ format(plan.reused) }}</b></span>
        <span>{{ t('Prefill slots per step', '1回の入力枠') }} <b>{{ plan.capacity }}</b></span>
      </div>
      <template v-if="plan.capacity">
        <div class="row">
          <span>{{ t('Iterations to finish', '必要な反復数') }} <b>{{ plan.chunks.length }}</b></span>
          <span>{{ t('Total prefill pairs per head', 'ヘッドごとの入力ペア総数') }} <b>{{ format(plan.pairs) }}</b></span>
        </div>
        <div class="bars" aria-hidden="true">
          <div v-for="chunk in plan.chunks" :key="chunk.start"
               :style="{ height: (100 * chunk.pairs / peak) + '%' }" />
        </div>
        <div class="row">
          <span>{{ t('First', '最初') }} <b>{{ format(plan.chunks[0].pairs) }}</b></span>
          <span>{{ t('Peak', '最大') }} <b>{{ format(peak) }}</b></span>
          <span>{{ t('Last', '最後') }} <b>{{ format(plan.chunks[plan.chunks.length - 1].pairs) }}</b></span>
        </div>
        {{ t('One bar per iteration, scaled to the busiest prefill chunk in this plan.',
             '棒は1反復の入力ペア数を示し、この計画の最大値を基準に描く。') }}
      </template>
      <b v-else>{{ t('Prefill stalls. Decode consumes the entire budget.', '全枠をデコードが使うため、入力が進まない。') }}</b>
      <div v-if="match === promptLength">
        {{ t('A full match still replays the last page for logits.', '完全一致でもロジットを得るため最後のページを再計算する。') }}
      </div>
    </div>
  </LlmExample>
</template>

<style scoped>
.bars { display: flex; align-items: flex-end; gap: 2px; height: 5rem; border-bottom: 1px solid var(--vp-c-divider); margin-block: 0.6rem; }
.bars div { flex: 1; background: var(--vp-c-brand-1); min-height: 1px; }
</style>
