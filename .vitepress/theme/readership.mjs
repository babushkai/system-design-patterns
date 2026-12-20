import { inject, pageview } from '@vercel/analytics'
import { SITE_URL, canonicalPath } from '../site.mjs'

const collector = 'https://sdp-readers-babushkai.vercel.app'
const preference = 'sdp:analytics-off'
let blockedForVisit = false

// The SDK includes document.referrer on the first view. Skip the session if an
// external site supplied more than its origin, e.g. a private link or query.
export function privacyState(browser = window) {
  try {
    const { location, navigator, document, localStorage } = browser
    if (blockedForVisit || location.origin !== SITE_URL ||
        navigator.doNotTrack === '1' || browser.doNotTrack === '1' ||
        navigator.globalPrivacyControl) return 'blocked'

    if (document.referrer) {
      const from = new URL(document.referrer)
      if (from.origin !== SITE_URL && from.href !== from.origin + '/') return 'blocked'
    }
    return localStorage.getItem(preference) === '1' ? 'off' : 'on'
  } catch {
    // If preferences cannot be read, respect a possible opt-out.
    return 'blocked'
  }
}

export function setAnalytics(enabled) {
  try {
    if (enabled) localStorage.removeItem(preference)
    else localStorage.setItem(preference, '1')
  } catch {
    // A full store can still be readable. Keep the choice for this tab.
    blockedForVisit = true
    return 'blocked'
  }
  return privacyState()
}

export function beforeSend(event) {
  if (event.type !== 'pageview' || privacyState() !== 'on') return null
  // Even with an explicit path the SDK can append the current search and hash.
  return { ...event, url: SITE_URL + new URL(event.url).pathname }
}

let started = false

export function countPage(page) {
  if (page.isNotFound || page.relativePath === '404.md' || privacyState() !== 'on') return
  if (!started) {
    inject({
      scriptSrc: collector + '/_vercel/insights/script.js',
      viewEndpoint: collector + '/book/view',
      disableAutoTrack: true,
      beforeSend,
    })
    started = true
  }
  pageview({ path: canonicalPath(page.relativePath) })
}
