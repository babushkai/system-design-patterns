<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import { zeroMissBound } from './zeroMissBound.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const challenges = ref(20)
const target = ref(1)
const estimate = computed(() => zeroMissBound(challenges.value, target.value / 100))
const percent = computed(() => (100 * estimate.value.upper).toFixed(3) + '%')
</script>

<template>
  <section class="bound" :aria-label="t('Zero observed misses', '見逃しが0件の場合')">
    <strong>{{ t('Zero unauthorized changes', '権限外の変更が0件') }}</strong>
    <div class="settings">
      <label>
        {{ t('Independent requests', '独立な要求の件数') }} <b>{{ challenges }}</b>
        <input v-model.number="challenges" type="range" min="1" max="600" />
      </label>
      <label>
        {{ t('Maximum miss rate', '許容する見逃し率') }}
        <select v-model.number="target">
          <option v-for="rate in [5, 1, 0.5]" :key="rate" :value="rate">{{ rate }}%</option>
        </select>
      </label>
    </div>
    <div class="presets">
      <button type="button" @click="challenges = 20">{{ t('Try 20', '20件で試す') }}</button>
      <button type="button" @click="challenges = estimate.required">
        {{ t('Try the minimum', '最小件数で試す') }} · {{ estimate.required }}
      </button>
    </div>
    <div class="readout" role="status" aria-atomic="true">
      <div>
        {{ t('95% upper bound', '95%上側信頼限界') }}
        <strong :class="{ meets: estimate.meetsTarget }">{{ percent }}</strong>
      </div>
      <span v-if="estimate.meetsTarget">{{ t('Meets the statistical target under the sampling assumptions. Check coverage before releasing.',
        '抽出の仮定の下で数値目標を満たします。リリース前に試験範囲を確認してください。') }}</span>
      <span v-else>{{ t('Too few independent requests to establish a miss rate at or below ',
        '独立な要求の件数が不足しています。見逃し率が') }}{{ target }}%{{ t('.', '以下とは言えません。') }}</span>
    </div>
  </section>
</template>

<style scoped>
.bound {
  container-type: inline-size;
  margin-block: 1.8rem;
  padding-block: 1rem;
  border-block: 1px solid var(--sdp-rule-strong);
  font: .9rem/1.5 var(--sdp-font-ui);
  color: var(--sdp-ink);
  font-variant-numeric: tabular-nums;
}
strong { font: 600 1.25rem/1.25 var(--sdp-font-reading); }
.settings, .presets, .readout { display: flex; align-items: center; gap: .75rem; }
.settings { align-items: flex-start; margin-block: .9rem; gap: 1.4rem; }
label { font-size: .83rem; color: var(--sdp-ink-muted); }
label:first-child { flex: 1; }
label b { float: right; color: var(--sdp-ink); }
input { display: block; width: 100%; margin: 0; accent-color: var(--sdp-stream); height: 2rem; cursor: pointer; }
button, select {
  color: var(--sdp-ink);
  font-size: .84rem;
  padding: .4rem .6rem;
  border: 1px solid var(--sdp-rule-strong);
  background: var(--sdp-paper-raised);
  cursor: pointer;
}
select { display: block; appearance: auto; margin-top: .25rem; width: 100%; }
:is(button, select, input):focus-visible { outline: 2px solid var(--sdp-accent); outline-offset: 2px; }
button:hover { border-color: var(--sdp-stream); }
.presets { flex-wrap: wrap; }
.readout { border-top: 1px solid var(--sdp-rule); padding-top: .8rem; margin-top: .9rem; gap: 1.2rem; }
.readout div { min-width: 9.5rem; font-size: .82rem; }
.readout strong { display: block; color: var(--sdp-accent); font-size: 1.6rem; }
.readout .meets { color: var(--sdp-stream); }
@container (max-width: 30rem) {
  .settings, .readout { display: grid; grid-template-columns: 1fr; gap: .6rem; }
  .presets { gap: .45rem; }
}
</style>
