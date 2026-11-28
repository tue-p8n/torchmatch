<script setup lang="ts">
// Sidebar navigation mode: the landing page sits in the docs layout too,
// so the section tree stays visible from the home page.
definePageMeta({ layout: "docs" });

const { data: page } = await useAsyncData("index", () =>
  queryCollection("landing").path("/").first(),
);
if (!page.value) {
  throw createError({
    statusCode: 404,
    statusMessage: "Page not found",
    fatal: true,
  });
}

const title = page.value.seo?.title || page.value.title;
const description = page.value.seo?.description || page.value.description;

useSeoMeta({
  titleTemplate: "",
  title,
  ogTitle: title,
  description,
  ogDescription: description,
});
</script>

<template>
  <ContentRenderer v-if="page" :value="page" :prose="false" />
</template>
