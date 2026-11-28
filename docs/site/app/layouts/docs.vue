<script setup lang="ts">
import type { ContentNavigationItem } from "@nuxt/content";

// Site override of the docyard theme's docs layout. The theme renders the
// whole tree as one accordion, so top-level sections can be collapsed.
// Here each top-level section is a fixed heading with its pages listed
// below it; only deeper levels (e.g. tutorial groups) stay collapsible.
// Top-level pages without children render as plain links.
const navigation = inject<Ref<ContentNavigationItem[]>>("navigation");
const navigationWithExtras = useExtendedNavigation(navigation);

// A section's own index page shows up as its first child; label it
// "Overview" so it doesn't repeat the section heading.
function relabelSelfChild(item: ContentNavigationItem) {
  return (item.children ?? []).map((child) =>
    child.path === item.path ? { ...child, title: "Overview" } : child,
  );
}

// Consecutive childless entries are grouped so they render as one list.
type Block =
  | { kind: "pages"; items: ContentNavigationItem[] }
  | {
      kind: "section";
      item: ContentNavigationItem;
      children: ContentNavigationItem[];
    };

const blocks = computed<Block[]>(() => {
  const out: Block[] = [];
  for (const item of navigationWithExtras.value) {
    if (item.children?.length) {
      out.push({ kind: "section", item, children: relabelSelfChild(item) });
    } else {
      const last = out.at(-1);
      if (last?.kind === "pages") last.items.push(item);
      else out.push({ kind: "pages", items: [item] });
    }
  }
  return out;
});
</script>

<template>
  <div
    class="w-full max-w-(--ui-container) mx-auto px-4 sm:px-6 lg:px-8 xl:px-12"
  >
    <UPage>
      <template v-if="blocks.length" #left>
        <UPageAside>
          <nav aria-label="Section navigation" class="docs-nav">
            <template v-for="(block, i) in blocks" :key="i">
              <UContentNavigation
                v-if="block.kind === 'pages'"
                highlight
                :navigation="block.items"
              />
              <div v-else class="docs-nav-section">
                <p class="docs-nav-heading">
                  {{ block.item.title }}
                </p>
                <UContentNavigation
                  highlight
                  default-open
                  :navigation="block.children"
                />
              </div>
            </template>
          </nav>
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

.docs-nav {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
}

.docs-nav-heading {
  margin: 0 0 0.5rem;
  padding-inline: 0.625rem;
  font-family: var(--font-mono);
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ui-text-highlighted);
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
