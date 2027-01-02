<script setup lang="ts">
import { useData } from 'vitepress'

defineProps<{ title: string }>()
defineEmits<{ reset: [] }>()
const { lang } = useData()
</script>

<template>
  <section class="llm-example" :aria-label="title">
    <header>
      <strong>{{ title }}</strong>
      <button type="button" @click="$emit('reset')">{{ lang.startsWith('ja') ? '初期値に戻す' : 'Reset' }}</button>
    </header>
    <slot />
  </section>
</template>

<style scoped>
.llm-example {
  margin: 1.8rem 0;
  padding: 1rem 0;
  border-block: 1px solid var(--vp-c-text-2);
  font: 0.88rem/1.6 var(--sdp-font-ui);
  font-variant-numeric: tabular-nums;
  color: var(--vp-c-text-2);
}
header, :deep(.row) {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 0.25rem 0.6rem;
}
strong, :deep(b) { color: var(--vp-c-text-1); }
strong { font: bold 1.18rem var(--sdp-font-reading); }
button { color: var(--vp-c-brand-1); text-decoration: underline; padding-block: 0.3rem; }
:deep(.presets) {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem 0.65rem;
  margin-top: 0.65rem;
}
:deep(.presets button) {
  min-height: 2.5rem;
  padding: 0.35rem 0.65rem;
  border: 1px solid var(--vp-c-border);
  border-radius: 0.35rem;
  color: var(--vp-c-brand-1);
  font-weight: 600;
}
:deep(.presets button:hover) { background: var(--vp-c-brand-soft); }
:deep(.controls) {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
  gap: 0.7rem 2rem;
  margin: 1rem 0;
}
:deep(input), :deep(select) {
  width: 100%;
  height: 2rem;
  accent-color: var(--vp-c-brand-1);
  cursor: pointer;
}
:deep(select) {
  appearance: auto;
  border: 1px solid var(--vp-c-border);
  background: var(--vp-c-bg);
  padding: 0 0.4rem;
}
:deep(:focus-visible) { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
:deep(.readout) { border-top: 1px solid var(--vp-c-divider); padding-top: 0.8rem; }
:deep(.meter) { display: flex; position: relative; margin: 0.6rem 1px; height: 1.35rem; background: var(--vp-c-bg-alt); }
:deep(.legend) { font-size: 0.8rem; margin-bottom: 0.5rem; }
:deep(.legend i) { display: inline-block; width: 0.7rem; height: 0.7rem; margin-right: 0.3rem; }
@media print { .llm-example { display: none; } }
</style>
