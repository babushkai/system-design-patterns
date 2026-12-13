# Chapter illustrations

The SVG files in this directory are the editable originals for the web edition.
They include their own type, artwork, and light and dark palettes. Edit the
SVG directly, then restart the preview or run `npm run docs:build`.

Each key in `index.json` is the first 20 hexadecimal digits of SHA-256 over
the trimmed Mermaid fence contents with LF line endings, including comments.
The value is the illustration filename without its extension. Identical
sources share an illustration. When the source changes, review the drawing
and update the key. Keep the old entry if another chapter still uses it.
The original Failure Domains plate uses an inline `%% illustration:` directive.

The build copies each illustration to a URL derived from the SVG bytes.
The full technical view uses the original Mermaid source. The build validator
checks that the primary images match the SVGs here and that the detail links
point to valid local SVGs.

Run `python3 scripts/validate_built_site.py` after the build and
`node scripts/check-diagram-contrast.mjs` to check both color schemes.
