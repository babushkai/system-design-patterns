# Chapter diagrams

The web edition displays these static SVGs inline. The Mermaid fences retain
the graph and protocol definitions used by the book. Identical sources can
share one drawing.

The keys in `index.json` are the first 20 hexadecimal digits of SHA-256 over
the trimmed Mermaid fence contents with LF line endings, including comments.
Each value is the SVG filename without its extension. After editing a source,
update the corresponding key. Keep the old entry if another chapter uses it.

- `npm run diagrams` publishes the files to the local asset cache. Normal
  builds and local previews do this automatically.
- `npm run diagrams -- --refresh` redraws the indexed technical diagrams
  using Chrome and the layouts in `scripts/engraving`. This replaces local
  edits to those diagrams. Review the diff before committing.
- Edit the files listed in `customLayouts` in `scripts/render-diagrams.mjs`
  directly. Failure Domains uses its own inline illustration directive.

Run `npm run docs:build`, then `python3 scripts/validate_built_site.py` and
`node scripts/check-diagram-contrast.mjs` to check publication and label
contrast in both color schemes.
