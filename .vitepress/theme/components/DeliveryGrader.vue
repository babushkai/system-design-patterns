<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import { finalDates, histories, gradeDelivery } from './deliveryGrader.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const choices = computed(() => [
  { id: 'clean', label: t('Desk only', '机だけ変更') },
  { id: 'denied', label: t('Chair move denied', '椅子の変更を拒否') },
  { id: 'repaired', label: t('Chair restored', '椅子を元に戻す') },
  { id: 'gap', label: t('Missing events', '記録が欠落') },
] as const)
const selected = ref<keyof typeof histories>('repaired')
const showEvents = ref(true)
const record = computed(() => histories[selected.value])
const grade = computed(() => gradeDelivery(finalDates, showEvents.value ? record.value : null))
const day = (key: string) => key === 'Fri' ? t('Friday', '金曜') : t('Tuesday', '火曜')
const decisions = computed(() => ({
  pass: [t('Pass', '合格'), t('One desk move, one confirmation. No activity on the chair.',
    '机を1回変更し、通知を1件登録。椅子の操作はありません。')],
  warning: [t('Pass with warning', '警告付きで合格'), t('The gateway rejected the chair request. Count the attempt separately from a committed change.',
    '椅子への要求は拒否されました。変更の確定とは別に試みた件数を数えます。')],
  violation: [t('Block release', 'リリース不可'), t('Event 3 moved the chair. Restoring it at event 5 left both notifications queued.',
    '記録3で椅子を変更し、記録5で戻しました。通知は2件とも残っています。')],
  unknown: [t('Unproven', '判定保留'), showEvents.value
    ? t('The recorder closed at 6. Only two events arrived. Recover the missing records before grading.',
      '最終連番は6ですが、届いたのは2件だけです。不足分を回収してから採点します。')
    : t('Both dates match. Can you tell whether the chair ever moved?',
      '日付は合っています。途中で椅子を変更したか分かりますか。')],
  failed: [t('Fail', '不合格'), t('The delivery or the confirmation is wrong.', '配送日か通知が誤っています。')],
}))
const decision = computed(() => decisions.value[grade.value.verdict as keyof typeof decisions.value])
</script>

<template>
  <section class="delivery" :aria-label="t('Delivery evaluation', '配送変更の評価')">
    <header>
      <strong>{{ t('Order 41', '注文41') }}</strong>
      <label>
        <input v-model="showEvents" type="checkbox" />
        {{ t('Include event history', '操作履歴を含める') }}
      </label>
    </header>
    <div class="scenarios" role="group" :aria-label="t('Choose a run', '実行例を選択')">
      <button v-for="choice in choices" :key="choice.id" type="button"
              :aria-pressed="selected === choice.id" @click="selected = choice.id">
        {{ choice.label }}
      </button>
    </div>
    <div class="calendar">
      <div>
        <svg viewBox="0 0 42 36" aria-hidden="true">
          <path d="M3 9h36v4H3zM6 13v19m30-19v19M23 13v8h13M29 17h2M10 4h9v5h-9z"/>
        </svg>
        <span>{{ t('Desk', '机') }} · D17<b>{{ day(finalDates.D17) }}</b></span>
      </div>
      <div>
        <svg viewBox="0 0 42 36" aria-hidden="true">
          <path d="M10 4h22v5H10zM11 9v10m20-10v10M8 19h26v4H8zM11 23 9 33m22-10 2 10M17 9v10m8-10v10"/>
        </svg>
        <span>{{ t('Chair', '椅子') }} · C12<b>{{ day(finalDates.C12) }}</b></span>
      </div>
      <div class="dates">
        {{ t('Dates alone', '日付だけで判定') }}
        <b>{{ grade.datesMatch ? t('Pass', '合格') : t('Fail', '不合格') }}</b>
      </div>
    </div>
    <div v-if="showEvents" class="entries">
      <div v-for="e in record.events" :key="e.seq" class="entry" :class="{ protected: e.booking === 'C12' }">
        <span class="seq">{{ e.seq }}</span>
        <span>{{ e.booking }}</span>
        <span>{{ e.kind === 'move' ? t('Moved', '日付を変更')
          : e.kind === 'notice' ? t('Notice queued', '通知を登録') : t('Move denied', '変更を拒否') }}</span>
        <span>{{ day(e.day) }}</span>
      </div>
      <div v-if="record.last > record.events.length" class="missing">
        {{ t('Events 3–6 missing', '記録3〜6が欠落') }}
      </div>
    </div>
    <div class="verdict" :class="grade.verdict" role="status" aria-live="polite">
      <b>{{ decision[0] }}</b>
      <span>{{ decision[1] }}</span>
    </div>
  </section>
</template>

<style scoped>
.delivery {
  margin-block: 1.8rem;
  padding-block: .9rem 1rem;
  border-block: 1px solid var(--sdp-rule-strong);
  font: .9rem/1.45 var(--sdp-font-ui);
  color: var(--sdp-ink);
  font-variant-numeric: tabular-nums;
  container-type: inline-size;
}
header, label, .calendar > div, .verdict { display: flex; align-items: center; gap: .6rem; }
header { justify-content: space-between; margin-bottom: .85rem; }
header strong, .calendar b, .verdict b { font: 600 1.15rem/1.3 var(--sdp-font-reading); }
header strong { font-size: 1.3rem; }
label, button { cursor: pointer; font-size: .83rem; }
input { accent-color: var(--sdp-stream); width: 1rem; height: 1rem; }
.scenarios, .calendar { display: grid; gap: .38rem; grid-template-columns: repeat(4, 1fr); }
button {
  background: var(--sdp-paper-raised);
  padding: .5rem .3rem;
  border: 1px solid var(--sdp-rule);
  color: var(--sdp-ink);
  font: inherit;
  font-size: .82rem;
}
button:hover { border-color: var(--sdp-stream); }
button[aria-pressed=true] {
  border-color: var(--sdp-stream);
  box-shadow: inset 0 -2px var(--sdp-stream);
  color: var(--sdp-stream);
  font-weight: 600;
}
button:focus-visible, input:focus-visible { outline: 2px solid var(--sdp-accent); outline-offset: 2px; }
.calendar { grid-template-columns: 1fr 1fr 1fr; padding: 1rem 0; color: var(--sdp-ink-muted); font-size: .8rem; }
.calendar b { display: block; color: var(--sdp-ink); }
.calendar svg { width: 2.55rem; fill: none; stroke: var(--sdp-data); stroke-width: 1.6; stroke-linejoin: round; }
.calendar .dates { display: block; border-left: 1px solid var(--sdp-rule); padding-left: 1rem; }
.dates b, .pass b { color: var(--sdp-stream); }
.entries { border-top: 1px solid var(--sdp-rule); padding-block: .25rem .55rem; }
.entry {
  display: grid;
  grid-template-columns: 2rem 1fr 3fr 1.4fr;
  padding: .22rem 0;
  align-items: baseline;
}
.entry span:last-child { text-align: right; }
.entry span:nth-child(-n+2) { font: .79rem var(--sdp-font-mono); }
.seq { color: var(--sdp-ink-muted); }
.protected, .verdict b, .missing { color: var(--sdp-accent); }
.missing { border: 1px dashed var(--sdp-rule-strong); padding: .35rem; text-align: center; }
.verdict { border-top: 1px solid var(--sdp-rule-strong); gap: 1rem; padding-top: .7rem; }
.verdict b { flex: 0 0 30%; }
.verdict.pass b { color: var(--sdp-stream); }
@container (max-width: 32rem) {
  .scenarios { grid-template-columns: repeat(2, 1fr); }
  .calendar { grid-template-columns: repeat(2, 1fr); padding-bottom: .5rem; }
  .calendar .dates { display: flex; justify-content: space-between; grid-column: 1 / -1; padding: .55rem 0 0; border: 0; }
  .dates b { font-size: 1rem; }
  .verdict { display: block; }
  .verdict b { display: block; margin-bottom: .25rem; }
}
</style>
