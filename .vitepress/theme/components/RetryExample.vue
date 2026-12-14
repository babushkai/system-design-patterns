<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData } from 'vitepress'

const { lang } = useData()
const ja = computed(() => lang.value.startsWith('ja'))
const layers = computed(() => ja.value ? ['入口', 'サービス A', 'サービス B'] : ['Edge', 'Service A', 'Service B'])
const attempts = ref([3, 3, 3])
const total = computed(() => attempts.value.reduce((a, b) => a * b, 1))
</script>

<template>
  <section class="worked-example" :aria-label="ja ? 'リトライの増幅' : 'Retry amplification'">
    <strong>{{ ja ? '1 件の要求で DB を最大何回呼ぶか？' : 'How many database calls can one request trigger?' }}</strong>
    <div class="layers">
      <label v-for="(layer, i) in layers" :key="i">{{ layer }}
        <select v-model="attempts[i]">
          <option v-for="n in 5" :key="n" :value="n">{{ n }}</option>
        </select>
      </label>
    </div>
    <div aria-live="polite">
      <b>{{ attempts.join(' × ') }} = {{ total }} {{ ja ? '回' : total === 1 ? 'call' : 'calls' }}</b>
      <div class="calls" aria-hidden="true">
        <i v-for="n in total" :key="n" :class="{ first: n === 1 }"></i>
      </div>
    </div>
    {{ ja ? '初回を含む試行回数です。すべての呼び出しが再試行可能な失敗を返し、期限内に全試行を使える場合の上限です。' : 'Each count includes the first attempt. This upper bound assumes every call fails with a retryable error and the deadline permits all attempts.' }}
    <div class="presets">
      <button type="button" @click="attempts = [3, 1, 1]">{{ ja ? '入口だけで再試行' : 'Retry only at the edge' }}</button>
      <button type="button" @click="attempts = [3, 3, 3]">{{ ja ? '各層で再試行' : 'Retry at all three layers' }}</button>
    </div>
  </section>
</template>

<style scoped>
.layers, .presets { display: flex; flex-wrap: wrap; gap: .6rem 1.4rem; margin-top: .8rem; }
.layers { margin-bottom: .8rem; }
.layers label { display: flex; align-items: center; gap: .55rem; }
.calls { display: flex; flex-wrap: wrap; gap: 3px; margin: .5rem 0 .75rem; }
.calls i { width: 7px; height: 15px; background: var(--sdp-accent); }
.calls .first { background: var(--sdp-ink); }
.presets button { color: var(--sdp-accent); text-decoration: underline; text-underline-offset: .25em; }
</style>
