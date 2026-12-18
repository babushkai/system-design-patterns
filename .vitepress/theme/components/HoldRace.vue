<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const time = ref(540)
const replacement = ref('same')
const early = computed(() => time.value < 480)
const badGuard = computed(() => !early.value && replacement.value === 'same')
const seat = computed(() => early.value ? t('Sold under H1', 'H1で販売済み')
  : replacement.value === 'none' ? t('Available', '空席') : t('Held under H2', 'H2で確保中'))
</script>

<template>
  <fieldset class="race">
    <legend>{{ t('Seat 14C · replay the capture', '座席14C · 決済通知を再現') }}</legend>
    <p>{{ t('H1 expires at 12:08:00. At equal times the new hold runs first. A late capture always requires a refund in this example.', 'H1の期限は12:08:00。同時なら新しい確保を先に処理し、期限後の課金は必ず返金する。') }}</p>
    <div class="inputs">
      <label>{{ t('Process P1 at', 'P1の処理時刻') }}
        <select v-model.number="time">
          <option value="479">12:07:59</option>
          <option value="480">12:08:00</option>
          <option value="540">12:09:00</option>
        </select>
      </label>
      <label>{{ t('H2 attempt at 12:08:00', '12:08:00のH2申請') }}
        <select v-model="replacement">
          <option value="same">{{ t('Same buyer', '同じ購入者') }}</option>
          <option value="other">{{ t('Another buyer', '別の購入者') }}</option>
          <option value="none">{{ t('No attempt', '申請なし') }}</option>
        </select>
      </label>
    </div>
    <div aria-live="polite">
      <p><strong>{{ seat }}</strong> · {{ early ? t('Issue one ticket', '1枚発券') : t('Refund P1 once', 'P1を一度だけ返金') }}</p>
      <p>{{ badGuard ? t('Checking buyer and current expiry alone would sell H2 against payment for H1. The hold IDs differ.', '購入者と現在の期限だけを確認するとH1の支払いでH2を販売してしまう。確保IDが異なる。')
        : early ? t('P1 matched a live H1. Any later request for H2 must fail.', 'P1は有効なH1と一致した。以降のH2申請は失敗する。')
        : t('H1 has expired. P1 cannot authorize a sale even if the seat is free.', 'H1は失効済み。空席でもP1では販売できない。') }}</p>
    </div>
  </fieldset>
</template>

<style scoped>
.race { margin: 1.5rem 0; min-width: 0; padding: 0 1rem; border: 1px solid var(--vp-c-divider); }
legend { font-weight: 600; padding: 0 .4rem; }
.inputs { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,13rem),1fr)); gap: .75rem; }
label { font-size: .9rem; }
select { display: block; appearance: auto; width: 100%; margin-top: .3rem; padding: .5rem; border: 1px solid var(--vp-c-divider); color: var(--vp-c-text-1); background: var(--vp-c-bg-soft); }
select:focus-visible { outline: 2px solid var(--vp-c-brand-1); }
</style>
