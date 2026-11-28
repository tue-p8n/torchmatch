<script setup lang="ts">
import type { ContentNavigationItem } from "@nuxt/content";

// Site navigation tree, shared by the desktop sidebar (layouts/docs.vue)
// and the mobile menu (AppHeader.vue). Each top-level section is a fixed
// heading with its pages listed below it, so it cannot be collapsed; only
// deeper groups (e.g. tutorial groups) stay collapsible. Top-level pages
// without children render as plain links.
defineProps<{ label: string }>();

const navigation = inject<Ref<ContentNavigationItem[]>>("navigation");
const navigationWithExtras = useExtendedNavigation(navigation);

// A section's own index page shows up as its first child, at every depth;
// label it "Overview" so it doesn't repeat the section's name.
function relabelSelfChild(
  items: ContentNavigationItem[],
  parentPath?: string,
): ContentNavigationItem[] {
  return items.map((item) => ({
    ...item,
    title: item.path === parentPath ? "Overview" : item.title,
    children: item.children?.length
      ? relabelSelfChild(item.children, item.path)
      : item.children,
  }));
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
      out.push({
        kind: "section",
        item,
        children: relabelSelfChild(item.children, item.path),
      });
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
  <nav :aria-label="label" class="docs-nav">
    <template v-for="(block, i) in blocks" :key="i">
      <UContentNavigation
        v-if="block.kind === 'pages'"
        highlight
        :navigation="block.items"
      />
      <div v-else>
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
</template>

<style>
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
</style>
