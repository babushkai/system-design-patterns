export const SITE_URL = 'https://design.babushkai.com'

// Both the canonical link and analytics use the published file, never the raw address bar.
export function canonicalPath(relativePath) {
  const clean = relativePath.replace(/\.md$/, '')
  return '/' + clean.replace(/(^|\/)index$/, '$1')
}
