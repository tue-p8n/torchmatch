<script setup lang="ts">
// Site override of the docyard theme's header. Navigation lives in the
// left sidebar on desktop, so the header carries only the logo, search,
// color mode, and icon links; below lg the menu button opens the same
// DocsNav tree the sidebar shows.
const { header } = useAppConfig();
const { backend } = useSearchBackend();
</script>

<template>
  <UHeader :to="header?.to || '/'">
    <template #title>
      <UColorModeImage
        v-if="header?.logo?.dark || header?.logo?.light"
        :light="header?.logo?.light || header?.logo?.dark || ''"
        :dark="header?.logo?.dark || header?.logo?.light || ''"
        :alt="header?.logo?.alt"
        class="h-6 w-auto shrink-0"
      />
      <AppLogo v-else />
    </template>

    <template #right>
      <template v-if="header?.search">
        <UContentSearchButton v-if="backend === 'content'" />
        <AppPagefindSearchButton v-else-if="backend === 'pagefind'" />
        <LazyAppAlgoliaSearch v-else-if="backend === 'algolia'" />
      </template>

      <UColorModeButton v-if="header?.colorMode" />

      <template v-if="header?.links">
        <UButton
          v-for="(link, index) of header.links"
          :key="index"
          v-bind="{ color: 'neutral', variant: 'ghost', ...link }"
        />
      </template>
    </template>

    <template #body>
      <DocsNav label="Mobile navigation" />
    </template>
  </UHeader>
</template>

<style>
/* Hairline bottom edge, continuous with the sidebar's right edge. */
header {
  box-shadow: 0 1px 0 0 var(--ui-border);
}

/* Let the logo shrink (and truncate) instead of overflowing the header
 * on narrow screens: both the title anchor and its flex parent default
 * to min-width: auto. */
header [data-slot="left"] {
  min-width: 0;
}
header a[data-slot="title"] {
  flex-shrink: 1;
  min-width: 0;
}
</style>
