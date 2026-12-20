<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'

const { lang } = useData()
const t = (en: string, ja: string) => lang.value.startsWith('ja') ? ja : en
const delay = ref(22)
const queue = ref(12)
const review = ref(false)
const takeover = ref(0)
const freshness = 220
const goal = 250

function reset() {
  delay.value = 22
  queue.value = 12
  review.value = false
  takeover.value = 0
}

// Relative milliseconds on the client clock. Stop wins a tie with release.
// The 220 ms lifetime starts at capture, even for an on-demand image.
function trace(live: boolean) {
  const link = delay.value
  const audioReady = 18 + link + 10
  const capture = (live ? 0 : audioReady + link) + 25
  const ready = Math.max(audioReady, capture + 8 + link + 15)
  const proposal = ready + queue.value + 52
  const dispatch = proposal + 8 + (review.value ? 65 : 0) + link + 6
  const paint = dispatch + 30
  const expiry = capture + freshness
  const stop = takeover.value || Infinity
  const stopped = stop <= Math.min(dispatch, expiry)
  const expired = !stopped && dispatch >= expiry
  const end = stopped ? stop : expired ? expiry : paint
  const boundaries = [0, ready, proposal, dispatch, paint].map(ms => Math.min(ms, end))
  const segments = boundaries.slice(1).map((ms, i) => ms - boundaries[i])
  return { live, capture, dispatch, paint, stopped, expired, end, segments }
}

const rows = computed(() => [trace(true), trace(false)])
const scale = computed(() => Math.max(300, ...rows.value.map(row => Math.ceil(row.end / 50) * 50)))
const pct = (ms: number) => (100 * ms / scale.value) + '%'
const stages = computed(() => [
  t('Inputs', '入力待ち'), t('Queue + model', '待機と推論'),
  t('Check + release', '検査と送出'), t('Paint', '描画'),
])
const lesson = computed(() => {
  const [live, requested] = rows.value
  if (live.stopped) {
    return t('Control returned before either release. No mark is drawn.',
      'どちらも送出前に利用者が制御を取り戻したため、印は描画されません。')
  }
  if (live.expired) {
    return t('The live frame expired before release. Request a fresh view and recheck the target.',
      '連続送信の画像が送出前に失効しました。最新の画面を取得して対象を確認し直します。')
  }
  if (requested.stopped) {
    return t('Only the live action was already released. Taking control cannot recall it.',
      '連続送信の操作だけが既に送出済みです。制御を取り戻しても取り消せません。')
  }
  const saved = requested.paint - live.paint
  const age = live.dispatch - live.capture
  return t(`Streaming saves ${saved} ms. Both frames are ${age} ms old at release.`,
    `連続送信で${saved}ミリ秒短縮します。どちらも送出時には取得から${age}ミリ秒が経過しています。`)
})
</script>

<template>
  <section class="trace" :aria-label="t('Compare two capture paths', '画面取得方式の比較')">
    <header>
      <strong>{{ t('Time to the first mark', '最初の印が見えるまで') }}</strong>
      <button type="button" @click="reset">{{ t('Reset', '初期値に戻す') }}</button>
    </header>
    <div class="controls">
      <label>
        <span>{{ t('One-way delay', '片道の遅延') }} <b>{{ delay }} ms</b></span>
        <input v-model.number="delay" type="range" min="5" max="100" :aria-valuetext="delay + ' ms'" />
      </label>
      <label>
        <span>{{ t('Model queue', 'モデルの待ち時間') }} <b>{{ queue }} ms</b></span>
        <input v-model.number="queue" type="range" min="0" max="120" :aria-valuetext="queue + ' ms'" />
      </label>
      <label class="extra">
        <input v-model="review" type="checkbox" />
        {{ t('Deeper check (+65 ms)', '追加検査（+65 ms）') }}
      </label>
      <label class="takeover">
        {{ t('Take control', '操作を引き取る') }}
        <select v-model.number="takeover">
          <option :value="0">{{ t('Never', '介入なし') }}</option>
          <option v-for="ms in [160, 170, 190, 260]" :key="ms" :value="ms">{{ ms }} ms</option>
        </select>
      </label>
    </div>
    <div class="key" aria-hidden="true">
      <span v-for="(stage, i) in stages" :key="stage"><i :class="'s' + i"></i>{{ stage }}</span>
    </div>
    <div class="axis" aria-hidden="true">
      <span>0</span>
      <span class="goal-label" :style="{ left: pct(goal) }">{{ t('Goal', '目標') }} {{ goal }} ms</span>
      <span>{{ scale }} ms</span>
    </div>
    <div v-for="row in rows" :key="String(row.live)" class="path">
      <div class="track" aria-hidden="true">
        <i v-for="(ms, i) in row.segments" :key="i" :class="'s' + i"
           :style="{ width: pct(ms) }" :title="stages[i] + ' · ' + ms + ' ms'"></i>
        <span class="goal" :style="{ left: pct(goal) }"></span>
      </div>
      <div class="outcome">
        <strong>{{ row.live ? t('Live video', '連続送信') : t('Requested image', '画像を要求') }}</strong>
        <span v-if="row.stopped">{{ t('Paused', '介入で保留') }} · {{ row.end }} ms</span>
        <span v-else-if="row.expired">{{ t('Frame expired', '画像が失効') }} · {{ row.end }} ms</span>
        <span v-else :class="{ late: row.paint > goal }">
          {{ t('Release', '送出') }} {{ row.dispatch }} → {{ t('paint', '表示') }} {{ row.paint }} ms
        </span>
      </div>
    </div>
    <div class="result" aria-live="polite">{{ lesson }}</div>
    <small>{{ t('Illustrative timings. Each frame expires 220 ms after capture.',
      '説明用の計算例。画像は取得から220ミリ秒で失効します。') }}</small>
  </section>
</template>

<style scoped>
.trace {
  border-block: 1px solid var(--sdp-rule-strong);
  margin: 1.8rem 0;
  padding: 1rem 0;
  font: 0.9rem/1.5 var(--sdp-font-ui);
  color: var(--sdp-ink);
  font-variant-numeric: tabular-nums;
}
header, label span, .outcome, .takeover, .axis {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: .25rem .6rem;
}
header strong { font: 600 1.15rem/1.4 var(--sdp-font-reading); }
button, select {
  border: 1px solid var(--sdp-rule);
  background: var(--sdp-paper-raised);
  padding: .3rem .6rem;
  color: inherit;
  cursor: pointer;
}
select { appearance: auto; }
:is(button, select, input):focus-visible { outline: 2px solid var(--sdp-accent); outline-offset: 3px; }
.controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
  align-items: center;
  gap: .65rem 1.6rem;
  padding: 1rem 0;
  border-bottom: 1px solid var(--sdp-rule);
}
input { accent-color: var(--sdp-accent); cursor: pointer; }
input[type=range] { display: block; width: 100%; height: 1.65rem; }
.extra { display: flex; align-items: center; gap: .55rem; }
.extra input { width: 1rem; height: 1rem; }
.key, .key span, .track { display: flex; align-items: center; }
.key { flex-wrap: wrap; gap: .2rem 1rem; margin-block: 1rem; font-size: .82rem; }
.key i { width: .66rem; height: .66rem; margin-right: .38rem; }
.s0 { background: var(--sdp-data); }
.s1 { background: var(--sdp-stream); }
.s2 { background: var(--sdp-decision); }
.s3 { background: var(--sdp-accent); }
.track { position: relative; height: .85rem; background: var(--sdp-paper-sunken); margin: .4rem 0; }
.track i { height: 100%; box-shadow: inset -1px 0 var(--sdp-paper); }
.goal { position: absolute; inset-block: -.23rem; border-left: 1.5px dashed var(--sdp-ink); }
.axis, small { color: var(--sdp-ink-muted); font-size: .8rem; }
.axis { position: relative; }
.goal-label { position: absolute; transform: translateX(-100%); white-space: nowrap; padding-right: .4rem; border-right: 1.5px dashed; }
.outcome { font-size: .86rem; }
.late { color: var(--sdp-accent); }
.path { margin-bottom: 1rem; }
.result { font-weight: 600; }
</style>
