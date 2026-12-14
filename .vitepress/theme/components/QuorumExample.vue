<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'

const { lang } = useData()
const ja = computed(() => lang.value.startsWith('ja'))
const replicas = ['A', 'B', 'C', 'D', 'E']
const writes = ref(3)
const reads = ref(3)
// Opposite ends of the same replica set realize the minimum intersection.
const overlap = computed(() => Math.max(0, writes.value + reads.value - replicas.length))
</script>

<template>
  <section class="worked-example" :aria-label="ja ? 'クォーラムの重なり' : 'Quorum overlap'">
    <strong>{{ ja ? '同じ 5 台で読み書きするとき' : 'How little can two quorums overlap?' }}</strong>
    <div class="quorums">
      <span>N = 5</span>
      <b v-for="name in replicas" :key="name">{{ name }}</b>
      <label>W
        <select v-model="writes" :aria-label="ja ? '書き込み確認数' : 'Write acknowledgements'">
          <option v-for="n in 5" :key="n" :value="n">{{ n }}</option>
        </select>
      </label>
      <span v-for="(name, i) in replicas" :key="'write'+name"
        :class="{ member: i < writes, shared: i < writes && i >= 5 - reads }">{{ i < writes ? 'v2' : 'v1' }}</span>
      <label>R
        <select v-model="reads" :aria-label="ja ? '読み取り応答数' : 'Read responses'">
          <option v-for="n in 5" :key="n" :value="n">{{ n }}</option>
        </select>
      </label>
      <span v-for="(name, i) in replicas" :key="'read'+name"
        :class="{ member: i >= 5 - reads, shared: i < writes && i >= 5 - reads }">{{ i < 5 - reads ? '—' : i < writes ? 'v2' : 'v1' }}</span>
    </div>
    <div aria-live="polite">
      <b>{{ ja ? '最小共通台数' : 'Minimum overlap' }} = max(0, {{ writes }} + {{ reads }} − 5) = {{ overlap }}</b>
      <div v-if="ja">左から W 台だけが v2 を保存し、右から R 台が応答する例です。
        {{ overlap ? '少なくとも ' + overlap + ' 台が v2 を返します。どの版を採用するかは読み取り側が決めます。' : '全応答が古い v1 のままでも読み取りが成立します。' }}</div>
      <div v-else>Only the leftmost W replicas stored v2. The rightmost R respond first.
        {{ overlap ? 'At least ' + overlap + (overlap === 1 ? ' reply carries' : ' replies carry') + ' v2. The reader still needs a rule to choose a version.' : 'The read can finish with only v1, even after the write succeeded.' }}</div>
    </div>
  </section>
</template>

<style scoped>
.quorums {
  display: grid;
  grid-template-columns: 5.4rem repeat(5, 1fr);
  align-items: center;
  text-align: center;
  gap: 5px;
  margin: .8rem 0;
  font: 500 .9rem/2.1 var(--sdp-font-mono);
}
.quorums label, .quorums span:first-child { text-align: left; }
.quorums span { color: var(--sdp-ink-muted); }
.quorums .member { background: var(--sdp-paper-sunken); color: var(--sdp-ink); }
.quorums .shared { color: var(--sdp-accent); font-weight: bold; box-shadow: inset 0 -2px currentColor; }
</style>
