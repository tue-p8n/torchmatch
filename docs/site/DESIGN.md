---
name: torchmatch
version: "1.0.0"
colors:
  # Site red (oklch hue 28, see app/assets/css/main.css). The theme derives
  # its primary ramp and hue-keyed accents (links, highlights) from this.
  primary:
    docyardHue: 28
typography:
  fonts:
    display: '"Recursive", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'
    body: '"Manrope", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'
    mono: '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
---

# torchmatch design tokens

The docyard theme reads this file
and emits its tokens in a stylesheet that loads after the site's own,
so the primary hue and type stack set in `app/assets/css/main.css`
only take effect when they are repeated here.
The fonts themselves are loaded through `@nuxt/fonts`
(see `nuxt.config.ts`).
