<script setup lang="ts">
// Site override of the docyard theme's docs layout: the left rail renders
// the shared DocsNav tree (fixed top-level sections) instead of the
// theme's fully collapsible accordion.
</script>

<template>
  <div
    class="w-full max-w-(--ui-container) mx-auto px-4 sm:px-6 lg:px-8 xl:px-12"
  >
    <UPage>
      <template #left>
        <UPageAside>
          <DocsNav label="Section navigation" />
        </UPageAside>
      </template>

      <div class="pt-6 sm:pt-8 lg:pt-10">
        <slot />
      </div>
    </UPage>
  </div>
</template>

<style>
aside {
  box-shadow: 1px 0 0 0 var(--ui-border);
}

/* Prose links: primary-700 / primary-300 for WCAG AA contrast, keyed off
 * the primary hue so the DESIGN.md palette reaches them. */
.docs-prose a.text-primary {
  color: light-dark(
    oklch(41% 0.15 var(--color-primary-hue)),
    oklch(78% 0.11 var(--color-primary-hue))
  ) !important;
}
</style>
