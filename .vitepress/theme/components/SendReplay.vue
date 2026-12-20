<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { useData } from 'vitepress'
import { inboxAt, makeReplay, moments, stateAt, timeout } from './sendReplay.mjs'

type Policy = 'retry' | 'stop' | 'reuse'
type Failure = 'receipt' | 'request'
const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const policy = ref<Policy | null>(null)
const failure = ref<Failure>('receipt')
const time = ref(timeout)
const playing = ref(false)
const replay = computed(() => makeReplay(failure.value, policy.value))
const end = computed(() => replay.value.end)
const complete = computed(() => time.value === end.value)
const decisions = computed(() => [
  { id: 'retry', name: t('Send again', '再送する'), detail: t('New ID · S2', '新しいID・S2') },
  { id: 'stop', name: t('Hold for review', '確認を待つ'), detail: t('No retry', '再送しない') },
  { id: 'reuse', name: t('Reuse send ID', '同じIDで再送'), detail: t('API · S1', 'API・S1') },
] as const)
const cases = computed(() => ([
  { id: 'receipt', name: t('Lost receipt', '応答が消失') },
  { id: 'request', name: t('Lost request', '要求が消失') },
] as const).map(item => ({ ...item, count: inboxAt(makeReplay(item.id, policy.value)).length })))

const state = computed(() => stateAt(replay.value, time.value))
const inbox = computed(() => inboxAt(replay.value, time.value))
const ticks = computed(() => moments(replay.value))
const copies = (count: number) => t(count === 1 ? '1 copy' : count + ' copies', count + '通')
const labels = computed(() => ({
  screen: t('On screen', '画面'),
  agent: t('Agent', 'エージェント'),
  service: t('Mail service', 'メールサーバー'),
}))
const lanes = ['screen', 'agent', 'service'] as const
const rows = computed(() => lanes.map(id => {
  const events = replay.value[id]
  const current = state.value[id]
  if (!current) return { id, events, state: t('Hidden', '非表示') }
  const key = current.value
  const states: Record<string, string> = {
    sending: t('Sending…', '送信中…'),
    frozen: t('No change', '変化なし'),
    sent: t('Sent', '送信済み'),
    attempt: t('Send ', '送信 ') + key,
    waiting: t('Waiting', '応答待ち'),
    timeout: t('No receipt', '応答なし'),
    retry: t('Retry ', '再送 ') + key,
    receipt: t('Receipt ', '受付済み ') + key,
    unresolved: t('Unresolved', '結果不明'),
    transit: t('In transit', '通信中'),
    dropped: t('No request', '未着'),
    matched: t('Found ', '登録済み ') + key,
    queued: t('Queued ', '送信待ち ') + key,
    delivered: copies(inbox.value.length) + t(' delivered', '配信済み'),
  }
  return { id, events, state: states[current.kind] }
}))
const sent = computed(() => state.value.screen.kind === 'sent')

const lesson = computed(() => {
  if (time.value < timeout) {
    if (!policy.value || state.value.service?.kind === 'transit') return t('The agent sends the chart under ID S1. It has no confirmation yet.',
      'エージェントは送信IDにS1を指定しました。まだ応答はありません。')
    return failure.value === 'receipt'
      ? t('The service accepted S1. Its receipt was lost, so the sender sees no progress.',
        'サーバーはS1を受け付けました。応答が届かず、送信者の画面には変化がありません。')
      : t('The request disappeared before the service could record S1.',
        'サーバーがS1を記録する前に要求が失われました。')
  }
  if (!policy.value) return t('No receipt after 600 ms. Choose a policy to reveal what happened.',
    '600ミリ秒たっても応答がありません。対応を選ぶと、何が起きたかを確認できます。')
  if (state.value.agent.kind === 'retry' && state.value.service.at < timeout) {
    return policy.value === 'reuse'
      ? t('Retry the same message with its original send ID, S1.', '元の送信IDであるS1を使い、同じメールを再送します。')
      : t('A second click creates a new send, S2.', 'もう一度クリックすると、新しい送信IDのS2が発行されます。')
  }
  if (failure.value === 'request') {
    if (policy.value === 'stop') return t('S1 never arrived. Pausing prevented a second attempt, so Mina received nothing.',
      'S1は届かず、再送もしていないため、ミナには何も届きません。')
    if (!inbox.value.length) return t('Only the retry entered the delivery queue.', '再送した分だけが送信待ちになりました。')
    return t('The first request never arrived. Only the retry delivered a copy to Mina.',
      '最初の要求はサーバーに届きませんでした。再送した分だけが処理され、ミナに1通届きました。')
  }
  if (policy.value === 'retry' && inbox.value.length === 1) return t('S1 has already arrived. S2 is now waiting for delivery.',
    'S1は既に届いています。S2は配信を待っています。')
  if (policy.value === 'retry' && !sent.value) return t('Both copies have arrived while the screen still says “Sending.”',
    '画面が「送信中」のまま、ミナには2通とも届きました。')
  if (policy.value === 'retry') return t('Mina received S1 and S2. The screen says “Sent” once because only the second receipt made it back.',
    'ミナにはS1とS2の2通が届きました。応答が戻ったのは2通目だけなので、画面の「送信済み」は一度だけです。')
  if (policy.value === 'stop') return t('Mina received S1. The agent still lacks a receipt, so it leaves the send unresolved.',
    'ミナにはS1が届きました。エージェントは応答を受け取れず、結果は未確認のままです。')
  return t('The service recognized S1 and returned its original receipt. No second message entered the queue.',
    'サーバーはS1を照合し、最初の受付結果を返しました。2通目は送信待ちになりません。')
})

let frame = 0
function pause() {
  if (frame) cancelAnimationFrame(frame)
  frame = 0
  playing.value = false
}
function play() {
  if (complete.value) time.value = 0
  const start = performance.now()
  const from = time.value
  playing.value = true
  function tick(now: number) {
    // Four wall-clock milliseconds per simulated millisecond, in 20 ms steps.
    time.value = Math.min(end.value, from + 20 * Math.floor(Math.max(0, now - start) / 80))
    if (complete.value) pause()
    else frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
}
function choose(next: Policy) {
  const first = !policy.value
  policy.value = next
  if (!first) return
  pause()
  time.value = end.value
  if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) play()
}
function scrub(event: Event) {
  pause()
  time.value = (event.target as HTMLInputElement).valueAsNumber
}
function step(direction: number) {
  pause()
  const target = direction < 0
    ? ticks.value.filter(tick => tick < time.value).at(-1)
    : ticks.value.find(tick => tick > time.value)
  if (target !== undefined) time.value = target
}
function reset() {
  pause()
  policy.value = null
  failure.value = 'receipt'
  time.value = timeout
}
onBeforeUnmount(pause)
</script>

<template>
  <section class="replay" :aria-label="t('Mail failure replay', 'メール送信失敗の再現')">
    <header>
      <strong>{{ t('Did Mina get the chart?', 'ミナにグラフは届いたか') }}</strong>
      <button class="reset" type="button" @click="reset">
        <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 3v4h4M2 7a6 6 0 1 1 1.5 5"/></svg>
        {{ t('Reset', '初期化') }}
      </button>
    </header>

    <div class="mail">
      <svg class="chart" viewBox="0 0 90 60" aria-hidden="true">
        <path d="M7 5h76v50H7z" fill="var(--sdp-paper)" stroke="currentColor"/>
        <path d="M14 13h22m-22 5h32M14 46h62" stroke="currentColor"/>
        <path d="M14 38l13-8 12 4 14-9 13-6 10 5v21H14z" fill="currentColor" opacity=".14"/>
        <path d="M14 38l13-8 12 4 14-9 13-6 10 5" stroke="currentColor" stroke-width="2" fill="none"/>
        <path d="M66 20v26" stroke="currentColor" stroke-dasharray="2 2"/>
        <circle cx="66" cy="19" r="4" fill="currentColor"/>
        <circle cx="66" cy="19" r="8" fill="none" stroke="currentColor" stroke-dasharray="3 2"/>
      </svg>
      <div class="message">
        <b>{{ t('April revenue', '4月の売上') }}</b>
        <span>{{ t('To Mina', '宛先　ミナ') }}</span>
      </div>
      <span class="send-state" :class="{ sent }">
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path v-if="sent" d="M2 8l4 4 8-9"/>
          <template v-else><circle cx="8" cy="8" r="6.5"/><path d="M8 4v4l3 2"/></template>
        </svg>
        {{ sent ? t('Sent', '送信済み') : t('Sending…', '送信中…') }}
      </span>
      <div class="inbox">
        <span>{{ t('Mina’s inbox', 'ミナの受信トレイ') }}</span>
        <div>
          <span v-if="!policy">{{ t('Hidden', '非表示') }}</span>
          <span v-else-if="!inbox.length">{{ t('Empty', '受信なし') }}</span>
          <span v-for="id in inbox" :key="id" class="envelope">
            <svg viewBox="0 0 24 18" aria-hidden="true">
              <rect x="1" y="1" width="22" height="16" rx="1"/>
              <path d="M1 2l11 8 11-8M1 16l8-8m6 0 8 8"/>
            </svg>{{ id }}
          </span>
        </div>
      </div>
    </div>

    <div class="timeline" :style="{ '--pos': (time / end) * 100 + '%' }">
      <div v-for="row in rows" :key="row.id" class="lane" :class="row.id">
        <span>{{ labels[row.id] }}</span>
        <div class="rail" :class="{ concealed: !row.events.length }" aria-hidden="true">
          <i v-for="e in row.events" :key="e.at" :class="{ past: e.at <= time }"
             :style="{ left: (e.at / end) * 100 + '%' }"></i>
        </div>
        <b>{{ row.state }}</b>
      </div>
      <div class="transport">
        <button type="button" @click="playing ? pause() : play()">
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <path v-if="playing" d="M5 2v12m6-12v12" stroke-width="3"/>
            <path v-else d="M4 2l9 6-9 6z" fill="currentColor"/>
          </svg>
          {{ playing ? t('Pause', '一時停止') : complete ? t('Replay', '再生') : t('Play', '再開') }}
        </button>
        <input type="range" min="0" :max="end" step="20" :value="time"
               :aria-label="t('Replay time', '再生時刻')" :aria-valuetext="time + ' ms'"
               @pointerdown="pause" @input="scrub"/>
        <div class="stepper">
          <button type="button" :aria-label="t('Previous event', '前のイベント')" :disabled="time === 0" @click="step(-1)">
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M11 3L6 8l5 5"/></svg>
          </button>
          <span>{{ time }} ms</span>
          <button type="button" :aria-label="t('Next event', '次のイベント')" :disabled="complete" @click="step(1)">
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3l5 5-5 5"/></svg>
          </button>
        </div>
      </div>
    </div>

    <fieldset class="policies">
      <legend>{{ t('Recovery at 600 ms', '600ミリ秒時点の対応') }}</legend>
      <div class="options">
        <button v-for="d in decisions" :key="d.id" type="button" :aria-pressed="policy === d.id"
                @click="choose(d.id)">
          <b>{{ d.name }}</b><span>{{ d.detail }}</span>
        </button>
      </div>
    </fieldset>
    <fieldset v-if="policy" class="histories">
      <legend>{{ t('Compare final deliveries', '最終的な配信数を比較') }}</legend>
      <div class="options">
        <button v-for="c in cases" :key="c.id" type="button" :aria-pressed="failure === c.id"
                @click="failure = c.id">
          <span>{{ c.name }}</span>
          <b>{{ copies(c.count) }}</b>
        </button>
      </div>
    </fieldset>
    <div class="lesson" role="status" :aria-live="playing ? 'off' : 'polite'">{{ lesson }}</div>
    <small>{{ t('Simulation only. The API queues each send ID once. A receipt confirms acceptance. Delivery is a separate event.',
      'シミュレーションです。APIは送信IDごとに1通だけ処理します。受付の応答と相手への配信は別の出来事です。') }}</small>
  </section>
</template>

<style scoped>
.replay {
  container-type: inline-size;
  margin-block: 1.8rem;
  padding-block: .9rem 1rem;
  border-block: 1px solid var(--sdp-rule-strong);
  font: .9rem/1.45 var(--sdp-font-ui);
  font-variant-numeric: tabular-nums;
  color: var(--sdp-ink);
}
header, .mail, .send-state, button { display: flex; align-items: center; gap: .45rem; }
header { justify-content: space-between; margin-bottom: .85rem; }
header strong { font: 600 1.22rem/1.25 var(--sdp-font-reading); }
button {
  justify-content: center;
  font: inherit;
  color: inherit;
  padding: .4rem .55rem;
  border: 1px solid var(--sdp-rule);
  background: var(--sdp-paper-raised);
  cursor: pointer;
}
button svg, .send-state svg {
  width: .95rem;
  height: .95rem;
  stroke: currentColor;
  fill: none;
  stroke-width: 1.5;
}
.reset, .transport button { font-size: .82rem; }
.mail {
  padding: .78rem 1rem;
  gap: .85rem;
  background: var(--sdp-paper-raised);
  border: 1px solid var(--sdp-rule);
}
.chart { width: 5rem; color: var(--sdp-data); }
.message span, .options button span, small { color: var(--sdp-ink-muted); font-size: .8rem; }
.message b { display: block; font: 600 1.1rem/1.45 var(--sdp-font-reading); }
.send-state { white-space: nowrap; color: var(--sdp-accent); margin-left: auto; font-size: .86rem; font-weight: 600; }
.sent { color: var(--sdp-stream); }
.inbox {
  min-width: 9.25rem;
  padding-left: 1.15rem;
  margin-left: .5rem;
  border-left: 1px solid var(--sdp-rule);
  font-size: .79rem;
  color: var(--sdp-ink-muted);
}
.inbox div, .envelope { display: flex; align-items: center; gap: .75rem; min-height: 1.6rem; }
.envelope { gap: .25rem; font: 600 .8rem var(--sdp-font-mono); color: var(--sdp-stream); }
.envelope + .envelope { color: var(--sdp-accent); }
.envelope svg { width: 1.2rem; stroke: currentColor; fill: none; stroke-width: 1.5; }
.timeline { padding-block: .65rem .82rem; border-bottom: 1px solid var(--sdp-rule); }
.lane, .transport {
  display: grid;
  grid-template-columns: 7rem 1fr 8.5rem;
  align-items: center;
  column-gap: .85rem;
  min-height: 2rem;
  font-size: .83rem;
}
.lane b, .transport span { text-align: right; }
.lane b { font-weight: 550; color: var(--lane); }
.screen { --lane: var(--sdp-data); }
.agent { --lane: var(--sdp-decision); }
.service { --lane: var(--sdp-stream); }
.rail { position: relative; height: 2px; background: var(--sdp-rule); }
.rail::before, .rail::after, .rail i { content: ''; position: absolute; }
.rail::before { width: var(--pos); height: 100%; background: var(--lane); }
.rail::after { left: var(--pos); top: -1rem; height: 2rem; border-left: 1px solid var(--sdp-ink-muted); }
.rail i {
  top: 50%;
  transform: translate(-50%, -50%);
  width: .56rem;
  height: .56rem;
  border-radius: 50%;
  border: 1.5px solid var(--lane);
  background: var(--sdp-paper);
  z-index: 1;
}
.rail .past { background: var(--lane); }
.concealed { height: .55rem; background: repeating-linear-gradient(-45deg, var(--sdp-rule) 0 2px, transparent 2px 5px); }
.concealed::before { display: none; }
.transport { margin-top: .5rem; }
.transport input { width: calc(100% + 1rem); margin: 0 -.5rem; min-width: 0; height: 2rem; accent-color: var(--sdp-accent); cursor: ew-resize; }
.stepper { display: flex; justify-content: space-between; align-items: center; }
.stepper button { width: 2rem; height: 2rem; padding: 0; }
.stepper button:disabled { opacity: .5; cursor: default; }
.stepper span { font: 600 .82rem var(--sdp-font-mono); }
fieldset { margin: .85rem 0 0; padding: 0; border: 0; min-width: 0; }
legend { font-size: .83rem; font-weight: 600; margin-bottom: .45rem; padding: 0; }
.options { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: .5rem; }
.options button { font-size: .87rem; line-height: 1.38; padding-block: .55rem; }
.policies button { flex-direction: column; gap: .12rem; }
.histories .options { grid-template-columns: repeat(2,minmax(0,1fr)); }
.histories button { justify-content: space-between; padding-inline: .8rem; flex-wrap: wrap; }
button[aria-pressed=true] {
  border-color: var(--sdp-accent);
  color: var(--sdp-accent);
  background: var(--sdp-accent-soft);
  box-shadow: inset 0 -2px var(--sdp-accent);
}
button:hover { border-color: var(--sdp-ink-muted); }
:is(button,input):focus-visible { outline: 2px solid var(--sdp-accent); outline-offset: 3px; }
.lesson { margin: .85rem 0 .35rem; font-weight: 550; }
small { display: block; }
@container (max-width: 34rem) {
  header strong { font-size: 1.08rem; }
  .mail { padding: .65rem; gap: .5rem; flex-wrap: wrap; }
  .inbox {
    padding: .4rem 0 0;
    margin: 0;
    border: 0;
    border-top: 1px solid var(--sdp-rule);
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .chart { width: 3.2rem; }
  .message b { font-size: .97rem; }
  .lane, .transport { grid-template-columns: 5.8rem 1fr 6.8rem; gap: .45rem; font-size: .78rem; }
  .transport { display: flex; justify-content: space-between; flex-wrap: wrap; }
  .transport input { order: -1; flex-basis: 100%; margin: 0; }
  .stepper { gap: .55rem; }
  .transport > button { min-width: 5.75rem; }
  .options, .histories button { gap: .25rem; }
  .options button, .transport button, .reset { font-size: .79rem; padding-inline: .25rem; }
  .options button span, .send-state { font-size: .75rem; }
  .histories button { flex-direction: column; }
  .reset svg { display: none; }
}
@container (max-width: 22rem) {
  .lane { grid-template-columns: 1fr 1fr; gap: .3rem; margin-bottom: .75rem; }
  .rail { grid-row: 2; grid-column: 1 / -1; margin-inline: .3rem; }
  .rail::after { top: -.35rem; height: .8rem; }
}
</style>
