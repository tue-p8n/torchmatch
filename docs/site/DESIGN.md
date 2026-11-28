---
name: torchmatch
version: "1.0.0"
typography:
  fonts:
    display: '"Recursive", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'
    body: '"Manrope", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'
    mono: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
---

# torchmatch design tokens

The docyard theme reads this file
and emits its tokens in a stylesheet that loads after the site's own,
so the type stack set in `app/assets/css/main.css`
only takes effect when it is repeated here.
The fonts themselves are loaded through `@nuxt/fonts`
(see `nuxt.config.ts`).
