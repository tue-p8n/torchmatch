<script setup lang="ts">
export interface AlgorithmRow {
  name: string;
  device: string;
  description: string;
}

defineProps<{
  items: AlgorithmRow[];
}>();

const pad = (n: number) => String(n).padStart(2, "0");
</script>

<template>
  <dl class="tm-algos">
    <div v-for="(item, index) in items" :key="item.name" class="tm-algo">
      <span class="tm-algo-index" aria-hidden="true">{{ pad(index + 1) }}</span>
      <dt class="tm-algo-head">
        <span class="tm-algo-name">{{ item.name }}</span>
        <span class="tm-algo-device">{{ item.device }}</span>
      </dt>
      <dd class="tm-algo-desc">{{ item.description }}</dd>
    </div>
  </dl>
</template>

<style scoped>
.tm-algos {
  list-style: none;
  margin: 1.5rem 0 2rem;
  padding: 0;
  border-top: 1px solid var(--ui-border);
}

.tm-algo {
  display: grid;
  grid-template-columns: 2rem minmax(0, 1fr);
  gap: 0.25rem 0.9rem;
  padding-block: 0.9rem;
  border-bottom: 1px solid var(--ui-border);
  align-items: baseline;
}

@media (min-width: 720px) {
  .tm-algo {
    grid-template-columns: 2rem minmax(11rem, 13.5rem) minmax(0, 1fr);
    column-gap: 1.25rem;
  }
}

.tm-algo-index {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  color: var(--ui-primary);
}

.tm-algo-head {
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}

.tm-algo-name {
  font-family: var(--font-display);
  font-weight: 600;
  font-size: 1.02rem;
  line-height: 1.25;
  color: var(--ui-text-highlighted);
}

.tm-algo-device {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--ui-text-dimmed);
}

.tm-algo-desc {
  margin: 0;
  grid-column: 2 / -1;
  font-size: 0.94rem;
  line-height: 1.5;
  color: var(--ui-text-muted);
}

@media (min-width: 720px) {
  .tm-algo-desc {
    grid-column: auto;
  }
}
</style>
