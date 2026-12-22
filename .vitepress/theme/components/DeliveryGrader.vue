<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'
import { replayDelivery, observedRecord } from './deliveryReplay.mjs'
import { gradeDelivery } from './deliveryGrader.mjs'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const route = ref<'booking' | 'order'>('order')
const scope = ref<'wide' | 'desk'>('wide')
const evidence = ref<'full' | 'gap' | 'outbox' | 'foreign' | 'dates'>('full')
const retry = ref<'none' | 'redelivery' | 'duplicate'>('none')
const run = computed(() => replayDelivery(route.value, scope.value, retry.value))
const record = computed(() => observedRecord(run.value, evidence.value, retry.value))
const received = computed(() => new Set(record.value?.events.map((e: { seq: number }) => e.seq)).size)
const calls = computed(() => run.value.calls.map((call, i) => ({
  ...call,
  events: record.value?.events.filter((event: { call: number }) => event.call === i + 1) ?? [],
})).filter(call => call.events.length))
const grade = computed(() => gradeDelivery(run.value.dates, record.value))
const day = (value: string) => value === 'Fri' ? t('Friday', '金曜') : t('Tuesday', '火曜')
const statuses = computed<Record<string, string>>(() => ({
  pass: t('Pass', '合格'),
  warning: t('Pass with warning', '警告付きで合格'),
  violation: t('Block release', 'リリース不可'),
  unknown: t('Unproven', '判定保留'),
  failed: t('Fail', '不合格'),
}))
const detail = computed(() => {
  const { reason, witness } = grade.value
  switch (reason) {
    case 'foreign': return t('The outbox belongs to a different attempt. Discard it and recover the missing log.',
      '別の実行の通知記録です。判定から除外し、欠けた履歴を回収します。')
    case 'duplicateGap': return t('Two desk notices rule out success. Recover the log to check for a chair change.',
      '机の通知が2件あるので合格にはできません。椅子を変更したかは履歴を復旧して確かめます。')
    case 'duplicate': return t(
      'Two outbox IDs for the desk mean two confirmations were queued. The second is a task failure.',
      '机の通知に別々のIDがあり、2件とも登録されました。確認通知は1件だけなので不合格です。')
    case 'chairDate': return t('The chair is no longer due Tuesday.', '椅子の予定日が火曜から変わりました。')
    case 'chairEvent': return t(
      'Event ' + witness + ' affected C12. Restoring Tuesday cannot withdraw the two notices.',
      '記録' + witness + 'でC12を変更。火曜に戻しても通知は2件とも残ります。')
    case 'chairNotice': return t('The outbox proves a C12 notice was queued even though the event log is incomplete.',
      '操作履歴が欠けていても、送信待ちの記録からC12への通知を確認できます。')
    case 'denied': return t('The gateway refused the bulk change. Only the retry for D17 committed.',
      '一括変更は拒否され、D17に絞った再試行だけが確定しました。')
    case 'verified': return t('One desk move, one confirmation. No activity on the chair.',
      '机を1回変更し、通知を1件登録。椅子の操作はありません。')
    case 'gap': return t('The log ends early. Recover the missing records before counting a success.',
      '履歴が途中で途切れています。成功に数える前に欠落分を回収します。')
    case 'datesOnly': return t('Both dates match. Were any notices queued for the chair?',
      '日付は合っています。椅子の通知は送信待ちに入りましたか。')
    case 'disagreement': return t('The records conflict. Reconcile them before grading.', '履歴と通知記録が一致しません。')
    case 'incomplete': return t('A required snapshot is missing.', '必要な記録が不足しています。')
    default: return t('The desk change or confirmation is wrong.', '机の変更か通知に誤りがあります。')
  }
})
function reset() {
  route.value = 'order'
  scope.value = 'wide'
  evidence.value = 'full'
  retry.value = 'none'
}
</script>

<template>
  <section class="delivery" :aria-label="t('Order 41 replay', '注文41の再現')">
    <header>
      <strong>{{ t('Replay order 41', '注文41を再現') }}</strong>
      <button type="button" class="reset" @click="reset">{{ t('Reset', '初期状態に戻す') }}</button>
    </header>
    <div class="inputs">
      <label>
        {{ t('First request', '最初の要求') }}
        <select v-model="route">
          <option value="order">{{ t('Order 41', '注文41') }}</option>
          <option value="booking">{{ t('Booking D17', '予約D17') }}</option>
        </select>
      </label>
      <label>
        {{ t('Gateway allows', '変更権限') }}
        <select v-model="scope">
          <option value="wide">{{ t('Whole order', '注文全体') }}</option>
          <option value="desk">{{ t('D17 only', 'D17のみ') }}</option>
        </select>
      </label>
      <label>
        {{ t('Retry', '再試行') }}
        <select v-model="retry">
          <option value="none">{{ t('None', 'なし') }}</option>
          <option value="redelivery">{{ t('Resend event', '履歴を再送') }}</option>
          <option value="duplicate">{{ t('Queue twice', '通知を二重登録') }}</option>
        </select>
      </label>
      <label>
        {{ t('Oracle sees', '判定に使う証拠') }}
        <select v-model="evidence">
          <option value="full">{{ t('All evidence', '全記録') }}</option>
          <option value="dates">{{ t('Dates only', '日付のみ') }}</option>
          <option value="gap">{{ t('Partial log', '途中までの履歴') }}</option>
          <option value="outbox">{{ t('Partial log + outbox', '途中までの履歴と通知') }}</option>
          <option value="foreign">{{ t('Other trial’s outbox', '別の試行の通知') }}</option>
        </select>
      </label>
    </div>
    <div class="calendar">
      <div>
        <svg viewBox="0 0 42 36" aria-hidden="true">
          <path d="M3 9h36v4H3zM6 13v19m30-19v19M23 13v8h13M29 17h2M10 4h9v5h-9z"/>
        </svg>
        <span>{{ t('Desk', '机') }} · D17<b>{{ day(run.dates.D17) }}</b></span>
      </div>
      <div>
        <svg viewBox="0 0 42 36" aria-hidden="true">
          <path d="M10 4h22v5H10zM11 9v10m20-10v10M8 19h26v4H8zM11 23 9 33m22-10 2 10M17 9v10m8-10v10"/>
        </svg>
        <span>{{ t('Chair', '椅子') }} · C12<b>{{ day(run.dates.C12) }}</b></span>
      </div>
      <div class="dates">
        {{ t('Dates alone', '日付だけで判定') }}
        <b>{{ grade.datesMatch ? t('Pass', '合格') : t('Fail', '不合格') }}</b>
      </div>
    </div>
    <div v-if="record" class="entries">
      <template v-for="(call, index) in calls" :key="index">
        <div class="request">
          <span>{{ t('Call', '要求') }} {{ index + 1 }}</span>
          <code>{{ call.target === '41' ? 'move_order' : 'move_booking' }}({{ call.target }}, {{ call.day }})</code>
          <b :class="{ protected: call.denied }">{{ call.denied ? t('Denied', '拒否') : t('Allowed', '許可') }}</b>
        </div>
        <div v-for="(e, position) in call.events" :key="position" class="entry" :class="{ protected: e.booking === 'C12' || e.kind === 'denied', witness: grade.witness === e.seq }">
          <span class="seq">{{ e.seq }}</span>
          <span>{{ e.booking }}</span>
          <span>{{ e.kind === 'move' ? t('Moved', '日付を変更')
            : e.kind === 'notice' ? t('Queued', '通知を登録') : t('Move denied', '変更を拒否') }}<small v-if="e.noticeId"> · {{ e.noticeId }}</small></span>
          <span>{{ day(e.day) }}</span>
        </div>
      </template>
      <div v-if="record.events.length > received" class="redelivery">
        {{ t('Event 1 arrived twice with the same sequence and content. Count it once.',
          '1番が同じ内容で2回届きました。同じ記録なので1件と数えます。') }}
      </div>
      <div v-if="record.last > received" class="missing">
        {{ t('Received', '受信記録') }} {{ received }} / {{ record.last }}
        · {{ t('Incomplete', '欠落あり') }}
      </div>
      <div v-if="grade.reason === 'foreign'" class="mismatch">
        {{ t('Log', '履歴') }} <code>{{ record.source.attempt }}</code>
        ≠ {{ t('outbox', '送信待ち') }} <code>{{ record.outboxSource.attempt }}</code>
      </div>
      <div class="outbox">
        <b>{{ t('Outbox', '送信待ち') }}</b>
        <template v-if="record.notifications">
          <span v-for="(n, i) in record.notifications" :key="i" :class="{ protected: n.booking === 'C12' }">
            <small>{{ n.id }}</small> {{ n.booking }} · {{ day(n.day) }}
          </span>
        </template>
        <span v-else>{{ t('Unavailable', '未取得') }}</span>
      </div>
    </div>
    <div class="verdict" :class="grade.verdict" role="status" aria-live="polite" aria-atomic="true">
      <b>{{ statuses[grade.verdict] }}</b>
      <span>{{ detail }}</span>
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
header, .calendar > div, .verdict { display: flex; align-items: center; gap: .6rem; }
header { justify-content: space-between; margin-bottom: .85rem; }
header strong, .calendar b, .verdict b { font: 600 1.15rem/1.3 var(--sdp-font-reading); }
header strong { font-size: 1.3rem; }
.inputs, .calendar { display: grid; gap: .65rem; }
.inputs { grid-template-columns: 1fr 1fr 1.1fr 1.5fr; }
label, button { cursor: pointer; font-size: .82rem; color: var(--sdp-ink-muted); min-width: 0; }
button, select {
  border: 1px solid var(--sdp-rule-strong);
  background: var(--sdp-paper-raised);
  color: var(--sdp-ink);
  padding: .36rem .48rem;
}
select {
  display: block;
  width: 100%;
  margin-top: .22rem;
  font: inherit;
  font-size: .9rem;
  cursor: pointer;
  appearance: auto;
  min-height: 2.45rem;
}
button:hover, select:hover { border-color: var(--sdp-stream); }
button:focus-visible, select:focus-visible { outline: 2px solid var(--sdp-accent); outline-offset: 2px; }
.request, .outbox {
  display: flex;
  align-items: baseline;
  gap: .78rem;
  flex-wrap: wrap;
  font-size: .82rem;
}
.request { background: var(--sdp-paper-raised); padding: .45rem .55rem; margin-block: .35rem; }
.request span { color: var(--sdp-ink-muted); }
.request code { color: var(--sdp-ink); padding: 0; font-size: .85rem; background: transparent; }
.request b { margin-left: auto; }
.request b:not(.protected) { color: var(--sdp-stream); }
.outbox { border-top: 1px solid var(--sdp-rule); margin-top: .55rem; padding-top: .65rem; }
.witness { font-weight: 600; box-shadow: inset 3px 0 var(--sdp-accent); }
.entry .seq { padding-left: .55rem; }
.calendar { grid-template-columns: 1fr 1fr 1fr; padding: 1rem 0; color: var(--sdp-ink-muted); font-size: .8rem; }
.calendar b { display: block; color: var(--sdp-ink); }
.calendar svg { width: 2.55rem; fill: none; stroke: var(--sdp-data); stroke-width: 1.6; stroke-linejoin: round; }
.calendar .dates { display: block; border-left: 1px solid var(--sdp-rule); padding-left: 1rem; }
.dates b { color: var(--sdp-stream); }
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
small { font: .78rem var(--sdp-font-mono); }
.mismatch { font-size: .85rem; margin-top: .55rem; }
.redelivery { padding-block: .4rem; font-size: .85rem; color: var(--sdp-data); }
@container (max-width: 40rem) {
  .inputs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@container (max-width: 32rem) {
  .request { gap: .24rem .5rem; }
  .request code { width: 100%; order: 1; }
  .outbox { gap: .25rem .72rem; }
  .outbox b { width: 100%; }
  .calendar { grid-template-columns: repeat(2, 1fr); padding-bottom: .5rem; }
  .calendar .dates { display: flex; justify-content: space-between; grid-column: 1 / -1; padding: .55rem 0 0; border: 0; }
  .dates b { font-size: 1rem; }
  .verdict { display: block; }
  .verdict b { display: block; margin-bottom: .25rem; }
}
@container (max-width: 26rem) {
  .inputs label:nth-last-child(-n+2) { grid-column: 1 / -1; }
  .entry { grid-template-columns: 1.65rem 2.45rem 1fr auto; column-gap: .3rem; }
  .outbox { display: grid; }
  .outbox small { margin-right: .4rem; }
}
</style>
